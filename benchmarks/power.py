"""Energy measurement. A second process samples the power at 20 Hz."""

import select
import subprocess
import sys
import time
from pathlib import Path

ORIN_RAILS = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")  # their sum is the power of the module


def power_sensor(gpu_uuid):
    """Returns a function that reads the power of the Jetson board or of the GPU board in W."""
    rails = []
    for hwmon in Path("/sys/class/hwmon").glob("hwmon*"):
        name = (hwmon / "name").read_text().strip()
        if name == "ina238":  # input of AGX Thor
            return lambda: int((hwmon / "power1_input").read_text()) / 1e6
        if name == "ina3221":
            for label in hwmon.glob("in?_label"):
                if label.read_text().strip() in ORIN_RAILS:
                    channel = label.name[2]
                    rails.append((hwmon / f"in{channel}_input", hwmon / f"curr{channel}_input"))
    if rails:
        return lambda: sum(int(mv.read_text()) * int(ma.read_text()) for mv, ma in rails) / 1e6

    import pynvml

    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
    return lambda: pynvml.nvmlDeviceGetPowerUsage(gpu) / 1e3


class EnergyMeter:
    """Context manager that sets joules to the energy used inside the with block."""

    def __init__(self, gpu_uuid):
        self.command = [sys.executable, __file__, f"GPU-{gpu_uuid}"]

    def __enter__(self):
        self.sampler = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.sampler.stdout.readline()  # waits for the first sample
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        seconds = time.perf_counter() - self.start
        watts, _ = self.sampler.communicate()  # stops the sampler by closing its stdin
        self.joules = float(watts) * seconds


if __name__ == "__main__":
    read = power_sensor(sys.argv[1])
    samples = [read()]
    print("ready", flush=True)
    while not select.select([sys.stdin], [], [], 0.05)[0]:
        samples.append(read())
    print(sum(samples) / len(samples))
