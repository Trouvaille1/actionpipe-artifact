"""Keeps the GPU busy until the SoC reaches a temperature in degrees Celsius: python benchmarks/warm_up.py 62"""

import sys
import time
from pathlib import Path

import torch


def temperature():
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        if (zone / "type").read_text().strip() == "tj-thermal":
            return int((zone / "temp").read_text()) / 1e3


target = float(sys.argv[1])
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
src, dst = torch.zeros(2, 2**29, device="cuda", dtype=torch.uint8)
reached = None
# The DRAM warms up more slowly than the SoC, so the load continues for 30 s at the target.
while reached is None or time.time() - reached < 30:
    for _ in range(8):
        a @ a
        dst.copy_(src)
    torch.cuda.synchronize()
    if temperature() < target:
        reached = None
    elif reached is None:
        reached = time.time()
print(f"{temperature():.0f} C")
