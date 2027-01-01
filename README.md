# ActionPipe

**ActionPipe: Cross-Request Pipelining for Autoregressive VLA Inference on Edge GPUs**

Autoregressive vision-language-action (VLA) models generate the tokens of an action one by one. Each of these Decode
steps handles a single token, so it is limited by memory bandwidth and leaves most of the compute capacity unused.
ActionPipe keeps the requests of recent frames in flight and packs the Prefill of the current request with one Decode
step of every previous request into a single forward pass. This merges their matrix-vector multiplications into matrix
multiplications without changing the model. Two fused CUDA operators write the KV cache into a ring buffer and shift it
in place. On Jetson AGX Orin, Jetson AGX Thor and RTX 5090, ActionPipe achieves 3.1x to 16.9x the throughput of Hugging
Face Transformers under the default workloads of OpenVLA-7B, VLA-0 and MiniVLA-VQ, and reduces the energy per request by
61% to 91%.

![Overview of ActionPipe](figures/overview.png)

This repository contains the library (`actionpipe/`), the performance benchmarks and success-rate evaluations of the
paper (`benchmarks/`), correctness tests (`tests/`), and the projects that we compare with or build on (`third_party/`).

## Getting started

### Tested platforms

| | Jetson AGX Orin | Jetson AGX Thor | RTX 5090 |
| --- | --- | --- | --- |
| System | JetPack 6.2.1 | JetPack 7.0 | driver 595 |
| CUDA | 12.6 | 13.0 | 12.8 |
| Python | 3.10 | 3.10 | 3.12 |

### Install

Install everything in a conda or virtual environment with this Python version.

```bash
git clone https://github.com/Trouvaille1/actionpipe-artifact.git && cd actionpipe-artifact
export PATH=/usr/local/cuda/bin:$PATH   # JetPack does not set it
pip install --upgrade pip setuptools wheel packaging psutil ninja
```

Install PyTorch and FlashAttention for your platform. On Jetson AGX Orin, FlashAttention needs a patch:

```bash
pip install torch==2.8.0 torchvision==0.23.0 triton==3.4.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
git submodule update --init third_party/flash-attention
git -C third_party/flash-attention submodule update --init csrc/cutlass
git -C third_party/flash-attention apply ../patches/flash-attention.patch
FLASH_ATTN_CUDA_ARCHS=87 pip install --no-build-isolation ./third_party/flash-attention
```

On Jetson AGX Thor:

```bash
pip install torch==2.9.1 torchvision==0.24.1 triton==3.5.1 --index-url https://download.pytorch.org/whl/cu130
FLASH_ATTN_CUDA_ARCHS=110 pip install --no-build-isolation flash-attn==2.8.3
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas   # also needed at runtime
```

On RTX 5090:

```bash
pip install torch==2.8.0 torchvision==0.23.0 triton==3.4.0
FLASH_ATTN_CUDA_ARCHS=120 pip install --no-build-isolation flash-attn==2.8.3
```

Then build ActionPipe and run the tests, which compare its operators with PyTorch and the pipeline with Transformers:

```bash
pip install --no-build-isolation -e .
pip install pytest && python -m pytest tests
```

## Usage

**Use ActionPipe in a control loop.** `enable_actionpipe()` replaces the function of the model that predicts an action.
The weights and the rest of the model stay the same. Every call takes one request (batch size 1).

```python
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor

from actionpipe.openvla import enable_actionpipe

processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
vla = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
).to("cuda")
enable_actionpipe(vla)

prompt = "In: What action should the robot take to put spoon on towel?\nOut:"
while True:
    inputs = processor(prompt, get_camera_image()).to("cuda", dtype=torch.bfloat16)
    action = vla.predict_action(**inputs, unnorm_key="bridge_orig")
```

Every call submits one frame and returns the action of the frame submitted six calls earlier, because an action of
OpenVLA has seven tokens. The first six results are therefore not valid. When the prompt length changes, for example
with a new instruction, the pipeline starts empty again. With `predict_action(..., flush=True)`, a call runs its own
frame through all stages and returns its action, but needs seven forward passes instead of one. The success-rate
evaluation uses this mode, so that every action belongs to the current observation.

For each request, ActionPipe performs the same computation as Transformers and differs only in the rounding of BF16.
Some tokens can therefore differ, as they also do between the attention implementations of Transformers.

`actionpipe.vla0`, `actionpipe.minivla` and `actionpipe.jacobi` provide `enable_actionpipe()` for VLA-0, MiniVLA-VQ and
the Jacobi decoding of CEED-VLA. An action of VLA-0 has 35 tokens and is returned 34 calls later.

**Reproduce the main results.** `end_to_end.py` prints the time per frame, the throughput, the peak GPU memory and the
energy per request. The first two commands are only for the Jetson boards.

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks   # lock the clocks
python benchmarks/warm_up.py 62            # warm the board up to 62 °C
python benchmarks/end_to_end.py --model openvla --system hf --energy
python benchmarks/end_to_end.py --model openvla --system actionpipe --energy
```

`libero_eval.py` measures the success rate on LIBERO. `third_party/README.md` describes how to install LIBERO:

```bash
python benchmarks/libero_eval.py --model openvla --suite libero_spatial --system hf
python benchmarks/libero_eval.py --model openvla --suite libero_spatial --system actionpipe
```

Both scripts also accept `--model vla0` and `--model minivla`, and `--help` lists the other options. The LIBERO suite of
MiniVLA-VQ is `libero_90`. `benchmarks/` also contains the scripts of the other experiments. `third_party/README.md`
describes the setup of SimplerEnv, CEED-VLA, llama.cpp and TensorRT Edge-LLM for them.

## Evaluation

![Throughput and energy per request](figures/results.png)

The figure shows the default workload of each model. The speedup is largest for VLA-0, which generates 35 tokens per
action. MiniVLA-VQ reaches 43.2 FPS on the RTX 5090.

For some matrix sizes, cuBLAS chooses a slow algorithm on AGX Thor and RTX 5090. `end_to_end.py` replaces it with a
faster algorithm of cuBLASLt that gives the same results, for HF and ActionPipe alike (`actionpipe/gemm_pin.py`).
