// FusedRoPEAndWriteKV and InPlaceKVShift. Both work on the Unified KV Ring Buffer of one layer, a tensor of shape
// (2, rows, kv_heads, head_dim) that stores K in plane 0 and V in plane 1.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>
#include <limits>

namespace {

constexpr int kThreads = 256;
constexpr int kVecsPerThread = 2;

// A buffer layout gives the first row of a stage's slot, the number of its rows that move to the next stage, and the
// row that a packed token is written to. The kernels take it as a template parameter.

// Autoregressive decoding: the slot of stage s holds L_P + s rows.
struct AutoregressiveLayout {
    int prefill_len;

    C10_HOST_DEVICE int base(int stage) const { return stage * prefill_len + stage * (stage - 1) / 2; }
    C10_HOST_DEVICE int shifted_rows(int stage) const { return prefill_len + stage; }
    C10_HOST_DEVICE int row(int token) const {
        const int stage = token < prefill_len ? 0 : token - prefill_len + 1;
        return base(stage) + token;  // the packed index of a token is also its row in the slot
    }
};

// Jacobi decoding: the slot of stage s >= 1 holds L_P prefill rows and J window rows. Every iteration rewrites the
// window rows before the attention, so only the prefill rows move.
struct JacobiLayout {
    int prefill_len;
    int window;

    C10_HOST_DEVICE int base(int stage) const {
        return stage == 0 ? 0 : stage * prefill_len + (stage - 1) * window;
    }
    C10_HOST_DEVICE int shifted_rows(int) const { return prefill_len; }
    C10_HOST_DEVICE int row(int token) const {
        const int stage = token < prefill_len ? 0 : (token - prefill_len) / window + 1;
        return token + stage * prefill_len;  // base(stage) + L_P + position in the window
    }
};

// One block per packed token. All heads of the token share its cos/sin row, staged in shared memory.
template <typename T, int kDim, typename Layout>
__global__ void fused_rope_and_write_kv_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                               const T* __restrict__ v, T* __restrict__ q_out, T* __restrict__ ring,
                                               const T* __restrict__ cos, const T* __restrict__ sin, int q_heads,
                                               int kv_heads, int ring_rows, Layout layout) {
    constexpr int kHalf = kDim / 2;
    const int token = blockIdx.x;

    __shared__ float c[kDim], s[kDim];
    const int thread = threadIdx.x;
    if (thread < kDim) {
        c[thread] = cos[token * kDim + thread];
        s[thread] = sin[token * kDim + thread];
    }
    __syncthreads();

    // Rotates elements d and d + D/2 of a head together.
    const auto rotate = [&](const T* in, T* out, int head, int d) {
        const float x = in[head * kDim + d], y = in[head * kDim + d + kHalf];
        out[head * kDim + d] = x * c[d] - y * s[d];
        out[head * kDim + d + kHalf] = y * c[d + kHalf] + x * s[d + kHalf];
    };

    q += token * q_heads * kDim;
    k += token * kv_heads * kDim;
    v += token * kv_heads * kDim;
    q_out += token * q_heads * kDim;
    T* k_ring = ring + layout.row(token) * kv_heads * kDim;
    T* v_ring = k_ring + ring_rows * kv_heads * kDim;

    int pair = thread;
    for (; pair < kv_heads * kHalf; pair += blockDim.x) {
        const int head = pair / kHalf, d = pair % kHalf;
        rotate(q, q_out, head, d);
        rotate(k, k_ring, head, d);
        v_ring[head * kDim + d] = v[head * kDim + d];
        v_ring[head * kDim + d + kHalf] = v[head * kDim + d + kHalf];
    }
    for (; pair < q_heads * kHalf; pair += blockDim.x) {  // the remaining query heads of grouped-query attention
        rotate(q, q_out, pair / kHalf, pair % kHalf);
    }
}

// Each thread copies the same 16-byte vectors of every slot, from the last stage to the first, so it reads a vector
// before overwriting it.
template <typename Layout>
__global__ void inplace_kv_shift_kernel(uint4* __restrict__ ring, int ring_rows, int row_vecs, int num_stages,
                                        Layout layout) {
    uint4* plane = ring + blockIdx.y * ring_rows * row_vecs;
    const int first = (blockIdx.x * kThreads + threadIdx.x) * kVecsPerThread;
    for (int stage = num_stages - 2; stage >= 0; --stage) {
        const int src = layout.base(stage) * row_vecs;
        const int dst = layout.base(stage + 1) * row_vecs;
        const int count = layout.shifted_rows(stage) * row_vecs;
#pragma unroll
        for (int i = first; i < first + kVecsPerThread; ++i) {
            if (i < count) {
                plane[dst + i] = plane[src + i];
            }
        }
    }
}

void check(const torch::Tensor& t, const char* name, at::IntArrayRef shape, at::ScalarType dtype) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.sizes() == shape && t.scalar_type() == dtype, name,
                " must be a contiguous ", dtype, " CUDA tensor of shape ", shape, ", got ", t.scalar_type(), " ",
                t.sizes());
}

int64_t num_rows(int64_t prefill_len, int64_t num_stages, int64_t window) {
    const int64_t decode_rows = window > 0 ? (num_stages - 1) * window : num_stages * (num_stages - 1) / 2;
    return num_stages * prefill_len + decode_rows;
}

template <typename Layout>
void launch_fused(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& q_out,
                  const torch::Tensor& ring, const torch::Tensor& cos, const torch::Tensor& sin, Layout layout) {
    AT_DISPATCH_REDUCED_FLOATING_TYPES(q.scalar_type(), "fused_rope_and_write_kv", [&] {
        auto* kernel = q.size(2) == 128 ? &fused_rope_and_write_kv_kernel<scalar_t, 128, Layout>
                                        : &fused_rope_and_write_kv_kernel<scalar_t, 64, Layout>;
        kernel<<<q.size(0), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            q.const_data_ptr<scalar_t>(), k.const_data_ptr<scalar_t>(), v.const_data_ptr<scalar_t>(),
            q_out.data_ptr<scalar_t>(), ring.data_ptr<scalar_t>(), cos.const_data_ptr<scalar_t>(),
            sin.const_data_ptr<scalar_t>(), q.size(1), k.size(1), ring.size(1), layout);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename Layout>
void launch_shift(const torch::Tensor& ring, int num_stages, Layout layout) {
    const int row_vecs = ring.size(2) * ring.size(3) * ring.element_size() / sizeof(uint4);
    const int vecs = layout.shifted_rows(num_stages - 2) * row_vecs;
    const int blocks = (vecs + kThreads * kVecsPerThread - 1) / (kThreads * kVecsPerThread);

    inplace_kv_shift_kernel<<<dim3(blocks, 2), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        static_cast<uint4*>(ring.data_ptr()), ring.size(1), row_vecs, num_stages, layout);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// Rotates Q into q_out, and writes V and the rotated K into the slots of their stages. Row i of cos/sin belongs to
// packed token i. window is the number of tokens per Jacobi stage, 0 for autoregressive decoding.
void fused_rope_and_write_kv(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                             const torch::Tensor& q_out, const torch::Tensor& ring, const torch::Tensor& cos,
                             const torch::Tensor& sin, int64_t prefill_len, int64_t num_stages, int64_t window) {
    const int64_t tokens = prefill_len + (num_stages - 1) * std::max<int64_t>(window, 1);
    const int64_t rows = num_rows(prefill_len, num_stages, window);
    const int64_t q_heads = q.size(1), kv_heads = k.size(1), dim = q.size(2);
    const auto dtype = q.scalar_type();

    TORCH_CHECK(dim == 64 || dim == 128, "head_dim must be 64 or 128, got ", dim);
    TORCH_CHECK(q_heads >= kv_heads, "got ", kv_heads, " KV heads for ", q_heads, " query heads");
    check(q, "q", {tokens, q_heads, dim}, dtype);
    check(k, "k", {tokens, kv_heads, dim}, dtype);
    check(v, "v", {tokens, kv_heads, dim}, dtype);
    check(q_out, "q_out", {tokens, q_heads, dim}, dtype);
    check(ring, "ring", {2, rows, kv_heads, dim}, dtype);
    check(cos, "cos", {tokens, dim}, dtype);
    check(sin, "sin", {tokens, dim}, dtype);
    TORCH_CHECK(ring.numel() <= std::numeric_limits<int>::max(), "the ring is too large for 32-bit indices");

    const int len = prefill_len;
    if (window > 0) {
        launch_fused(q, k, v, q_out, ring, cos, sin, JacobiLayout{len, static_cast<int>(window)});
    } else {
        launch_fused(q, k, v, q_out, ring, cos, sin, AutoregressiveLayout{len});
    }
}

// Moves the KV data of every stage to the slot of the next stage.
void inplace_kv_shift(const torch::Tensor& ring, int64_t prefill_len, int64_t num_stages, int64_t window) {
    check(ring, "ring", {2, num_rows(prefill_len, num_stages, window), ring.size(2), ring.size(3)},
          ring.scalar_type());
    TORCH_CHECK(ring.size(2) * ring.size(3) * ring.element_size() % sizeof(uint4) == 0,
                "a ring row must be a multiple of 16 bytes");
    if (num_stages == 1) {
        return;
    }
    const int len = prefill_len;
    if (window > 0) {
        launch_shift(ring, num_stages, JacobiLayout{len, static_cast<int>(window)});
    } else {
        launch_shift(ring, num_stages, AutoregressiveLayout{len});
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_rope_and_write_kv", &fused_rope_and_write_kv);
    m.def("inplace_kv_shift", &inplace_kv_shift);
}
