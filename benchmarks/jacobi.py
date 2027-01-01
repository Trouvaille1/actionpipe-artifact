"""Autoregressive and Jacobi decoding of 3 actions (S = 21) with the model of CEED-VLA.

The system ceed-vla needs the submodule third_party/CEED-VLA and Transformers 4.40.1.
"""

import argparse
import functools
import json
import sys
from pathlib import Path
from types import ModuleType

import torch
from huggingface_hub import snapshot_download

from actionpipe import jacobi
from measure import time_requests
from workloads import OpenVLA

CEED_VLA = Path(__file__).parents[1] / "third_party" / "CEED-VLA"
CHECKPOINT = "openvla-7b+libero_10_no_noops+b16+lr-0.0005+lora-r32+dropout-0.0--image_aug-ac3-80000-ckpt"
DATASET = "libero_10_no_noops"
ACTION_TOKENS = 21
WINDOW = ACTION_TOKENS + 1  # with the end-of-sequence token


def ceed_vla_class():
    """Imports the model of CEED-VLA without the training dependencies of its packages."""
    for name in ("prismatic", "prismatic.training", "prismatic.vla"):
        sys.modules[name] = package = ModuleType(name)
        package.__path__ = [str(CEED_VLA.joinpath(*name.split(".")))]
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction

    return OpenVLAForActionPrediction


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=["hf", "actionpipe", "ceed-vla", "actionpipe-jacobi"], required=True)
    parser.add_argument("--quantize", choices=["bf16", "int8", "int4"], default="bf16")
    parser.add_argument("--iterations", type=int, default=22, help="m in the paper")
    parser.add_argument("--requests", type=int, default=20)
    args = parser.parse_args()

    checkpoint = Path(snapshot_download("chenpyyy/openvla-ac", allow_patterns=f"{CHECKPOINT}/*"), CHECKPOINT)
    model_class = ceed_vla_class() if args.system == "ceed-vla" else None
    workload = OpenVLA(checkpoint, args.quantize, DATASET, model_class)
    workload.model.norm_stats = json.loads((checkpoint / "dataset_statistics.json").read_text())
    workload.configure("actionpipe" if args.system == "actionpipe" else "hf", None, ACTION_TOKENS)
    if args.system == "actionpipe-jacobi":
        jacobi.enable_actionpipe(workload.model, args.iterations, WINDOW)
        workload.pipelined = True
    elif args.system == "ceed-vla":
        predict_action = functools.partial(
            workload.model.predict_action_jacobi_kv,
            unnorm_key=DATASET,
            max_new_tokens=WINDOW,
            max_iter=args.iterations,
            max_new_seq_len=0,  # decodes a single window
        )
        workload.run = lambda inputs: predict_action(**inputs)

    time_requests(workload, args.iterations + 4 if workload.pipelined else 5)  # fills the pipeline
    times = time_requests(workload, args.requests)
    result = f"{times.mean():.1f} ± {times.std():.1f} ms, {1e3 / times.mean():.3f} FPS"
    print(f"{args.system} {args.quantize} m={args.iterations}: {result}")


if __name__ == "__main__":
    main()
