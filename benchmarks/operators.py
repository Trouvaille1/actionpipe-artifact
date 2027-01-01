"""Time per call of FusedRoPEAndWriteKV and InPlaceKVShift for one decoder layer.

The copy column is the time that an on-device copy takes to read and write the same amount of data.
"""

import argparse
import itertools
import math

import torch

from actionpipe.ops import cuda_ops, torch_ops, triton_ops
from actionpipe.ring import RingLayout
from device import copy_bandwidth

# query heads, KV heads, head dimension and default L_P of each model
SHAPES = {"openvla": (32, 32, 128, 273), "vla0": (16, 2, 128, 221), "minivla": (14, 2, 64, 300)}
STAGES = {"openvla": [7, 16, 24, 32], "vla0": [35], "minivla": [7]}
BACKENDS = {"PyTorch": torch_ops, "ActionFlow": triton_ops, "ActionPipe": cuda_ops}


def random_tensor(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def fused_call(ops, layout, heads, kv_heads, dim):
    tokens = sum(layout.q_lens)
    q, q_out = random_tensor(2, tokens, heads, dim)
    k, v = random_tensor(2, tokens, kv_heads, dim)
    cos, sin = random_tensor(2, tokens, dim)
    ring = random_tensor(2, layout.num_rows, kv_heads, dim)
    return lambda: ops.fused_rope_and_write_kv(q, k, v, q_out, ring, cos, sin, layout)


def fused_bytes(layout, heads, kv_heads, dim):
    """Reads and writes Q, K and V, and reads cos and sin."""
    return 2 * sum(layout.q_lens) * dim * (2 * heads + 4 * kv_heads + 2)


def shift_call(ops, layout, heads, kv_heads, dim):
    ring = random_tensor(2, layout.num_rows, kv_heads, dim)
    return lambda: ops.inplace_kv_shift(ring, layout)


def shift_bytes(layout, heads, kv_heads, dim):
    """Reads and writes K and V."""
    return 2 * sum(layout.kv_lens[:-1]) * dim * 4 * kv_heads


OPERATORS = {"FusedRoPEAndWriteKV": (fused_call, fused_bytes), "InPlaceKVShift": (shift_call, shift_bytes)}


def microseconds_per_call(new_call, num_bytes, repeats=200):
    """Replays a CUDA graph of many calls, which excludes the launch overhead of the CPU.

    The calls take turns on several buffers, so that no call finds its data in the L2 cache.
    """
    num_buffers = math.ceil(4 * torch.cuda.get_device_properties(0).L2_cache_size / num_bytes)
    calls = itertools.cycle([new_call() for _ in range(num_buffers)])
    for _ in range(25):
        next(calls)()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            next(calls)()
    graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    torch.cuda.synchronize()
    return 1e3 * start.elapsed_time(end) / repeats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=SHAPES, default="openvla")
    parser.add_argument("--stages", type=int, nargs="+", help="S in the paper")
    args = parser.parse_args()

    *shape, prefill_len = SHAPES[args.model]
    bandwidth = copy_bandwidth()
    print(f"{'us per call':28}" + "".join(f"{name:>12}" for name in [*BACKENDS, "copy"]))
    for name, (new_call, count_bytes) in OPERATORS.items():
        for S in args.stages or STAGES[args.model]:
            layout = RingLayout(prefill_len, S)
            num_bytes = count_bytes(layout, *shape)
            times = [
                microseconds_per_call(lambda: new_call(ops, layout, *shape), num_bytes) for ops in BACKENDS.values()
            ]
            times.append(num_bytes / bandwidth / 1e3)
            print(f"{name:22}S = {S:<2}" + "".join(f"{time:12.1f}" for time in times), flush=True)


if __name__ == "__main__":
    main()
