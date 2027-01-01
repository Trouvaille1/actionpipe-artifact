// BF16 GEMMs with a cuBLASLt algorithm that is chosen once, used by gemm_pin.py.
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <torch/extension.h>

#include <vector>

namespace {

#define CHECK_CUBLAS(call)                                                               \
    do {                                                                                 \
        const cublasStatus_t status = (call);                                            \
        TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, #call, " failed with ", (int)status); \
    } while (0)

constexpr uint64_t kMaxWorkspace = 32 << 20;

cublasLtHandle_t handle() {
    static cublasLtHandle_t handle = [] {
        cublasLtHandle_t h;
        CHECK_CUBLAS(cublasLtCreate(&h));
        return h;
    }();
    return handle;
}

// y = x W^T for x of shape (m, k) and W of shape (n, k), the operation of a linear layer. PyTorch describes it to
// cuBLAS in the same way.
struct Problem {
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t w, x, y;

    Problem(int64_t n, int64_t k, int64_t m) {
        const cublasOperation_t transpose = CUBLAS_OP_T;
        CHECK_CUBLAS(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&w, CUDA_R_16BF, k, n, k));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&x, CUDA_R_16BF, k, m, k));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&y, CUDA_R_16BF, n, m, n));
    }
    ~Problem() {
        cublasLtMatmulDescDestroy(op);
        cublasLtMatrixLayoutDestroy(w);
        cublasLtMatrixLayoutDestroy(x);
        cublasLtMatrixLayoutDestroy(y);
    }
    Problem(const Problem&) = delete;
    Problem& operator=(const Problem&) = delete;
};

cublasLtMatmulAlgo_t find_algorithm(const Problem& p, int index, int count) {
    cublasLtMatmulPreference_t preference;
    CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&preference));
    CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                      &kMaxWorkspace, sizeof(kMaxWorkspace)));
    std::vector<cublasLtMatmulHeuristicResult_t> results(count);
    int found = 0;
    CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(handle(), p.op, p.w, p.x, p.y, p.y, preference, count, results.data(),
                                                &found));
    cublasLtMatmulPreferenceDestroy(preference);
    TORCH_CHECK(index < found, "cuBLASLt proposes only ", found, " algorithms");
    return results[index].algo;
}

}  // namespace

// Runs m rows with candidate `index` of the `count` algorithms that cuBLASLt proposes for source_m rows.
class PinnedGemm {
  public:
    PinnedGemm(int64_t n, int64_t k, int64_t m, int64_t source_m, int index, int count)
        : problem_(n, k, m), algorithm_(find_algorithm(Problem(n, k, source_m), index, count)) {
        cublasLtMatmulHeuristicResult_t result;
        CHECK_CUBLAS(cublasLtMatmulAlgoCheck(handle(), problem_.op, problem_.w, problem_.x, problem_.y, problem_.y,
                                             &algorithm_, &result));
        workspace_size_ = result.workspaceSize;
    }

    torch::Tensor operator()(const torch::Tensor& x, const torch::Tensor& w) const {
        TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() && w.is_contiguous());
        auto shape = x.sizes().vec();
        shape.back() = w.size(0);
        torch::Tensor y = at::empty(shape, x.options());
        torch::Tensor workspace = at::empty({workspace_size_}, x.options().dtype(at::kByte));
        const float alpha = 1, beta = 0;
        CHECK_CUBLAS(cublasLtMatmul(handle(), problem_.op, &alpha, w.data_ptr(), problem_.w, x.data_ptr(), problem_.x,
                                    &beta, y.data_ptr(), problem_.y, y.data_ptr(), problem_.y, &algorithm_,
                                    workspace.data_ptr(), workspace_size_, at::cuda::getCurrentCUDAStream()));
        return y;
    }

  private:
    Problem problem_;
    cublasLtMatmulAlgo_t algorithm_;
    int64_t workspace_size_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<PinnedGemm>(m, "PinnedGemm")
        .def(py::init<int64_t, int64_t, int64_t, int64_t, int, int>())
        .def("__call__", &PinnedGemm::operator());
}
