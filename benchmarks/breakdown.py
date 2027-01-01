"""GPU time per request by category. nsys from NVIDIA Nsight Systems traces the kernels."""

import argparse
import sqlite3
import subprocess
import sys
import tempfile
from bisect import bisect_right
from collections import Counter

import torch
from torch import nn
from torch.cuda import nvtx
from transformers.cache_utils import DynamicCache
from transformers.integrations import flash_attention
from transformers.models.llama import modeling_llama
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl

from actionpipe import layers
from actionpipe.ops import cuda_ops
from measure import time_requests
from workloads import WORKLOADS

CATEGORIES = ["Vision encoder", "GEMM", "GEMV", "Attention", "RoPE + KV", "LM head"]
PHASES = ["Prefill", "Decode"]  # of the LLM, only for OpenVLA with HF
NSYS = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--export=sqlite"]
NSYS += ["--capture-range=cudaProfilerApi", "--capture-range-end=stop"]


def label(owner, name, category):
    """Marks the kernels that owner.name() launches with a category."""
    fn = getattr(owner, name)

    def wrapper(*args, **kwargs):
        with nvtx.range(category(*args, **kwargs) if callable(category) else category):
            return fn(*args, **kwargs)

    setattr(owner, name, wrapper)


def label_model(model):
    """Kernels outside of all labels belong to the category Other."""
    if hasattr(model, "vision_backbone"):  # OpenVLA
        vision, llm = [model.vision_backbone, model.projector], model.language_model
        label(llm, "forward", lambda input_ids, **_: "Prefill" if input_ids is None else "Decode")
    else:  # VLA-0
        vision, llm = [model.visual], model
    for module in vision:
        label(module, "forward", "Vision encoder")
    label(llm.lm_head, "forward", "LM head")
    for module in llm.model.modules():
        if isinstance(module, nn.Linear):
            label(module, "forward", lambda x: "GEMV" if x.shape[:-1].numel() == 1 else "GEMM")

    label(flash_attention, "_flash_attention_forward", "Attention")
    label(modeling_qwen2_5_vl, "_flash_attention_forward", "Attention")
    label(layers, "varlen_attention", "Attention")

    label(modeling_llama, "apply_rotary_pos_emb", "RoPE + KV")
    label(modeling_qwen2_5_vl, "apply_multimodal_rotary_pos_emb", "RoPE + KV")
    label(modeling_qwen2_5_vl, "repeat_kv", "RoPE + KV")
    label(DynamicCache, "update", "RoPE + KV")
    label(cuda_ops, "fused_rope_and_write_kv", "RoPE + KV")
    label(cuda_ops, "inplace_kv_shift", "RoPE + KV")


def new_workload(args):
    workload = WORKLOADS[args.model]()
    workload.configure(args.system, workload.prompt_tokens, workload.action_tokens)
    time_requests(workload, 5 if args.system == "hf" else workload.action_tokens + 3)  # fills the pipeline
    return workload


def run_traced(workload, num_requests):
    label_model(workload.model)
    requests = [workload.new_inputs() for _ in range(num_requests)]
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for inputs in requests:
        workload.run(inputs)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def gpu_time_by_label(trace, names):
    """Milliseconds of all kernels, copies and memsets by the label that they were launched in."""
    db = sqlite3.connect(trace)
    events = db.execute("SELECT start, end, text FROM NVTX_EVENTS ORDER BY start")
    labels = [event for event in events if event[2] in names]
    starts = [start for start, _, _ in labels]

    times = Counter()
    tables = {name for name, in db.execute("SELECT name FROM sqlite_master")}
    for table in tables & {f"CUPTI_ACTIVITY_KIND_{kind}" for kind in ("KERNEL", "MEMCPY", "MEMSET")}:
        launches = f"{table} JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS launch USING (correlationId)"
        for launch, duration in db.execute(f"SELECT launch.start, {table}.end - {table}.start FROM {launches}"):
            i = bisect_right(starts, launch) - 1
            name = labels[i][2] if i >= 0 and launch < labels[i][1] else "Other"
            times[name] += duration / 1e6
    if not times:
        raise RuntimeError("nsys has not recorded any GPU activity")
    return times


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["openvla", "vla0"], default="openvla")
    parser.add_argument("--system", choices=["hf", "actionpipe"], default="actionpipe")
    parser.add_argument("--requests", type=int, default=5, help="number of traced requests")
    parser.add_argument("--traced", action="store_true", help=argparse.SUPPRESS)  # the process started by nsys
    args = parser.parse_args()
    if args.traced:
        return run_traced(new_workload(args), args.requests)

    with tempfile.TemporaryDirectory() as directory:
        subprocess.run([*NSYS, f"--output={directory}/trace", sys.executable, *sys.argv, "--traced"], check=True)
        times, phases = (gpu_time_by_label(f"{directory}/trace.sqlite", names) for names in (CATEGORIES, PHASES))
    total = time_requests(new_workload(args), 20).mean()  # without the overhead of the tracing
    busy = sum(times.values()) / args.requests
    for name in [*CATEGORIES, "Other"]:
        print(f"{name:16}{times[name] / args.requests:9.1f} ms")
    print(f"{'GPU idle':16}{total - busy:9.1f} ms\n{'Total':16}{total:9.1f} ms")
    for name in PHASES:
        if phases[name]:
            print(f"{name:16}{phases[name] / args.requests:9.1f} ms")


if __name__ == "__main__":
    main()
