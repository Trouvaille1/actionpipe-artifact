"""Time per request, peak GPU memory and energy per request.

python benchmarks/end_to_end.py --model openvla --system actionpipe --action-tokens 7 16 24 32
"""

import argparse
import itertools

import torch

from actionpipe.gemm_pin import pin_gemms
from measure import energy_per_request, time_requests
from workloads import WORKLOADS


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=WORKLOADS, default="openvla")
    parser.add_argument("--system", choices=["hf", "packing_only", "actionpipe"], default="actionpipe")
    parser.add_argument("--quantize", choices=["bf16", "int8", "int4"], default="bf16")
    parser.add_argument("--prompt-tokens", type=int, nargs="+", help="I in the paper")
    parser.add_argument("--action-tokens", type=int, nargs="+", help="S in the paper")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--energy", action="store_true")
    args = parser.parse_args()
    if args.model != "openvla" and (args.quantize != "bf16" or args.system == "packing_only"):
        parser.error("packing_only, int8 and int4 are only available for openvla")
    if args.model == "minivla" and (args.prompt_tokens or args.action_tokens):
        parser.error("the token counts of minivla are fixed")

    workload = WORKLOADS[args.model](**({"quantize": args.quantize} if args.model == "openvla" else {}))
    pin_gemms(workload.model)
    prompt_tokens = args.prompt_tokens or [workload.prompt_tokens]
    action_tokens = args.action_tokens or [workload.action_tokens]
    for S, I in itertools.product(action_tokens, prompt_tokens):
        workload.configure(args.system, I, S)
        time_requests(workload, 5 if args.system == "hf" else S + 3)  # fills the pipeline
        torch.cuda.reset_peak_memory_stats()
        times = time_requests(workload, args.requests)
        memory = torch.cuda.max_memory_allocated() / 2**30
        result = f"{times.mean():.1f} ± {times.std():.1f} ms, {1e3 / times.mean():.2f} FPS, {memory:.2f} GiB"
        if args.energy:
            result += f", {energy_per_request(workload):.1f} J"
        print(f"{args.model} {args.system} {args.quantize} I={I} S={S}: {result}", flush=True)


if __name__ == "__main__":
    main()
