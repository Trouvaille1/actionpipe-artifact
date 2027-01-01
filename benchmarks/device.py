"""Peak BF16 GEMM throughput and copy bandwidth of the GPU."""

import torch

# (M, K, N) of square matrices and of two linear layers of VLA-0
SHAPES = [(n, n, n) for n in (2048, 4096, 8192, 16384)] + [(512, 2048, 2048), (4096, 2048, 11008)]


def seconds_per_call(fn, seconds=0.5):
    """GPU time of a call, averaged over about the given number of seconds."""

    def measure(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters / 1e3

    measure(5)
    return measure(max(5, int(seconds / measure(3))))


def gemm_tflops(m, k, n):
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
    return 2 * m * k * n / seconds_per_call(lambda: a @ b) / 1e12


def copy_bandwidth(size=2**30):
    """Bytes read and written per second, in GB/s."""
    src, dst = torch.zeros(2, size, device="cuda", dtype=torch.uint8)
    return 2 * size / seconds_per_call(lambda: dst.copy_(src)) / 1e9


if __name__ == "__main__":
    peak = max(gemm_tflops(*shape) for shape in SHAPES)
    bandwidth = copy_bandwidth()
    ridge = 1e3 * peak / bandwidth
    print(f"{torch.cuda.get_device_name()}: {peak:.1f} TFLOPS, {bandwidth:.1f} GB/s, {ridge:.0f} FLOP/Byte")
