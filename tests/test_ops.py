"""FusedRoPEAndWriteKV and InPlaceKVShift against separate PyTorch operators."""

import pytest
import torch

from actionpipe.ops import cuda_ops, torch_ops, triton_ops
from actionpipe.ring import RingLayout

AUTOREGRESSIVE = [(7, 0), (35, 0)]  # stages, window
JACOBI = [(3, 22), (23, 22)]


@pytest.fixture(params=[(32, 32, 128), (16, 2, 128), (14, 2, 64)], ids=["openvla", "vla0", "minivla"])
def shape(request):
    return request.param


@pytest.fixture(
    params=[(cuda_ops, *x) for x in AUTOREGRESSIVE + JACOBI] + [(triton_ops, *x) for x in AUTOREGRESSIVE],
    ids=lambda x: "-".join([x[0].__name__.split(".")[-1], *map(str, x[1:])]),
)
def ops_and_layout(request):
    ops, num_stages, window = request.param
    return ops, RingLayout(50, num_stages, window)


def random_tensor(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def test_fused_rope_and_write_kv(ops_and_layout, shape):
    ops, layout = ops_and_layout
    heads, kv_heads, dim = shape
    tokens = sum(layout.q_lens)
    q, q_out = random_tensor(2, tokens, heads, dim)
    k, v = random_tensor(2, tokens, kv_heads, dim)
    angles = 100 * torch.rand(tokens, dim, device="cuda")
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    ring = random_tensor(2, layout.num_rows, kv_heads, dim)

    expected_q, expected_ring = q_out.float(), ring.float()
    torch_ops.fused_rope_and_write_kv(
        *(x.float() for x in (q, k, v)), expected_q, expected_ring, cos.float(), sin.float(), layout
    )
    ops.fused_rope_and_write_kv(q, k, v, q_out, ring, cos, sin, layout)
    torch.testing.assert_close(q_out.float(), expected_q, rtol=0.01, atol=0.02)
    torch.testing.assert_close(ring[0].float(), expected_ring[0], rtol=0.01, atol=0.02)
    assert torch.equal(ring[1].float(), expected_ring[1])


def test_inplace_kv_shift(ops_and_layout, shape):
    ops, layout = ops_and_layout
    _, kv_heads, dim = shape
    ring = random_tensor(2, layout.num_rows, kv_heads, dim)
    expected = ring.clone()
    torch_ops.inplace_kv_shift(expected, layout)
    ops.inplace_kv_shift(ring, layout)
    assert torch.equal(ring, expected)
