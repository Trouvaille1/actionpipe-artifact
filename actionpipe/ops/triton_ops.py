import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm_kernel(x_ptr, weight_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    y = x * tl.rsqrt(tl.sum(x * x, axis=0) / N + eps) * weight
    tl.store(out_ptr + row * N + cols, y.to(x_ptr.dtype.element_ty), mask=mask)


def rms_norm(x, norm):
    """Applies the RMSNorm module norm to x of shape (1, L, D)."""
    out = torch.empty_like(x)
    L, D = x.shape[1:]
    _rms_norm_kernel[(L,)](x, norm.weight, out, D, norm.variance_epsilon, BLOCK=triton.next_power_of_2(D))
    return out


@triton.jit
def _rotate(x_ptr, out_ptr, cos_lo, sin_lo, cos_hi, sin_hi, HALF: tl.constexpr):
    d = tl.arange(0, HALF)
    lo = tl.load(x_ptr + d)
    hi = tl.load(x_ptr + HALF + d)
    tl.store(out_ptr + d, lo * cos_lo - hi * sin_lo)
    tl.store(out_ptr + HALF + d, hi * cos_hi + lo * sin_hi)


@triton.jit
def _fused_kernel(
    q_ptr, k_ptr, v_ptr, q_out_ptr, ring_ptr, cos_ptr, sin_ptr, prefill_len, plane_stride,
    Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr, HALF: tl.constexpr,
):  # fmt: skip
    """One program per token and head."""
    token = tl.program_id(0)
    head = tl.program_id(1)
    stage = tl.maximum(token - prefill_len + 1, 0)
    row = stage * prefill_len + stage * (stage - 1) // 2 + token

    d = tl.arange(0, HALF)
    cos_lo = tl.load(cos_ptr + token * DIM + d)
    sin_lo = tl.load(sin_ptr + token * DIM + d)
    cos_hi = tl.load(cos_ptr + token * DIM + HALF + d)
    sin_hi = tl.load(sin_ptr + token * DIM + HALF + d)

    q_offset = (token * Q_HEADS + head) * DIM
    _rotate(q_ptr + q_offset, q_out_ptr + q_offset, cos_lo, sin_lo, cos_hi, sin_hi, HALF)
    if head < KV_HEADS:
        kv_offset = (token * KV_HEADS + head) * DIM
        ring_offset = (row * KV_HEADS + head) * DIM
        _rotate(k_ptr + kv_offset, ring_ptr + ring_offset, cos_lo, sin_lo, cos_hi, sin_hi, HALF)
        cols = tl.arange(0, DIM)
        tl.store(ring_ptr + plane_stride + ring_offset + cols, tl.load(v_ptr + kv_offset + cols))


def fused_rope_and_write_kv(q, k, v, q_out, ring, cos, sin, layout):
    tokens, heads, dim = q.shape
    _fused_kernel[(tokens, heads)](
        q, k, v, q_out, ring, cos, sin, layout.prefill_len, ring.stride(0),
        Q_HEADS=heads, KV_HEADS=k.shape[1], DIM=dim, HALF=dim // 2,
    )  # fmt: skip


@triton.jit
def _shift_kernel(ring_ptr, plane_stride, row_stride, prefill_len, dim, STAGES: tl.constexpr, DIM: tl.constexpr):
    """One program per row offset, head and plane. The last stage moves first."""
    row = tl.program_id(0)
    head = tl.program_id(1)
    plane = tl.program_id(2)
    cols = tl.arange(0, DIM)
    mask = cols < dim  # the conference version takes the width at run time
    for i in tl.static_range(STAGES - 1):
        stage = STAGES - 2 - i
        if row < prefill_len + stage:
            src = stage * prefill_len + ((stage * (stage - 1)) >> 1) + row
            dst = src + prefill_len + stage
            ptr = ring_ptr + plane * plane_stride + head * dim + cols
            x = tl.load(ptr + src * row_stride, mask=mask, other=0.0)
            tl.store(ptr + dst * row_stride, x, mask=mask)


def inplace_kv_shift(ring, layout):
    _, _, heads, dim = ring.shape
    _shift_kernel[(layout.max_seqlen_k - 1, heads, 2)](
        ring, ring.stride(0), ring.stride(1), layout.prefill_len, dim, STAGES=layout.num_stages, DIM=dim
    )
