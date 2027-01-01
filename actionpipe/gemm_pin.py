"""Pins the cuBLASLt algorithms of the linear layers at sizes where cuBLAS chooses a slow one.

On AGX Thor and RTX 5090, the cuBLAS versions listed in pins/ choose algorithms that are up to 4.8x slower than those of
neighboring sizes for some BF16 GEMMs of the LLMs. Each table gives the algorithm to use for a weight shape and a number
of rows M as [M', i], which is candidate i of cuBLASLt for M' rows.
"""

import json
import warnings
from importlib import metadata
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

TABLES = {(11, 0): "thor.json", (12, 0): "rtx5090.json"}


def pin_gemms(model):
    """Applies the table of this GPU to the linear layers of a model. Does nothing on other GPUs."""
    name = TABLES.get(torch.cuda.get_device_capability())
    if name is None:
        return
    table = json.loads((Path(__file__).parent / "pins" / name).read_text())
    package, version = table["package"], table["version"]
    try:
        installed = metadata.version(package)
    except metadata.PackageNotFoundError:
        installed = None
    if installed != version:
        warnings.warn(f"GEMM algorithms are not pinned: {name} is for {package} {version}, found {installed}")
        return
    for module in model.modules():
        if type(module) is nn.Linear and module.bias is None and module.weight.dtype == torch.bfloat16:
            pins = table["pins"].get("x".join(map(str, module.weight.shape)))
            if pins is not None:
                module.forward = pinned_forward(module.weight, {int(m): pin for m, pin in pins.items()})


def pinned_forward(weight, pins):
    n, k = weight.shape
    gemms = {}

    def forward(x):
        m = x.numel() // k
        if m not in pins:
            return F.linear(x, weight)
        if m not in gemms:
            gemms[m] = new_gemm(x, weight, m, *pins[m])
        return gemms[m](x, weight)

    return forward


def new_gemm(x, weight, m, source_m, index):
    from . import _cublaslt

    # Index 0 is the result of a query for the best algorithm, the others belong to a query for 12 candidates.
    gemm = _cublaslt.PinnedGemm(*weight.shape, m, source_m, index, 12 if index else 1)
    if not torch.equal(gemm(x, weight), F.linear(x, weight)):
        raise RuntimeError(f"the algorithm pinned for {tuple(weight.shape)} and M = {m} changes the result")
    return gemm
