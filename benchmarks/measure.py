import time

import numpy as np
import torch

from power import EnergyMeter


def time_requests(workload, count):
    """Milliseconds per request, without the preprocessing of the inputs."""
    times = []
    for _ in range(count):
        inputs = workload.new_inputs()
        torch.cuda.synchronize()
        start = time.perf_counter()
        workload.run(inputs)
        torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - start))
    return np.array(times)


def energy_per_request(workload, seconds=60):
    """Joules per request, with the preprocessing of the inputs."""
    count = 0
    with EnergyMeter(torch.cuda.get_device_properties(0).uuid) as meter:
        start = time.perf_counter()
        while time.perf_counter() - start < seconds:
            workload.run(workload.new_inputs())
            count += 1
        torch.cuda.synchronize()
    return meter.joules / count
