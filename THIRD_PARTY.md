# Third-party material

The code of this repository is released under the MIT License (`LICENSE`). Some files are derived from other projects,
and the evaluation uses software and model weights that have their own licenses.

## Derived code

| Files | Project | License |
| --- | --- | --- |
| `actionpipe/openvla.py`, `benchmarks/libero_eval.py` | OpenVLA, <https://github.com/openvla/openvla> | MIT, Copyright (c) 2024 Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti |
| `actionpipe/minivla.py`, `benchmarks/simpler_env_policies.py` | openvla-mini, <https://github.com/Stanford-ILIAD/openvla-mini> | MIT, Copyright (c) 2024 Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti |
| `actionpipe/jacobi.py` | CEED-VLA, <https://github.com/OpenHelix-Team/CEED-VLA> | MIT, Copyright (c) 2024 Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti |
| `actionpipe/minivla.py` (action decoder) | VQ-BeT, <https://github.com/jayLEE0301/vq_bet_official> | MIT, Copyright (c) 2024 Seungjae Lee |
| `actionpipe/vla0.py` (M-RoPE tables) | Transformers, <https://github.com/huggingface/transformers> | Apache-2.0 |

The permission notice of the MIT License is the one in `LICENSE`. The patches in `third_party/patches/` contain lines of
the projects they change and have the licenses of these projects.

## Submodules

| Project | License |
| --- | --- |
| CEED-VLA, LIBERO, SimplerEnv-OpenVLA, llama.cpp | MIT |
| flash-attention | BSD-3-Clause |
| TensorRT-Edge-LLM | Apache-2.0 |

## Model weights

The scripts download the weights from the Hugging Face Hub.

| Model | Source | License |
| --- | --- | --- |
| OpenVLA-7B | `openvla/openvla-7b`, `openvla/openvla-7b-finetuned-libero-*` | MIT; the base model Llama 2 has the Llama 2 Community License |
| VLA-0 | `ankgoyal/vla0-libero` | CC BY-NC 4.0; the base model Qwen2.5-VL-3B has the Qwen Research License |
| MiniVLA-VQ | `Stanford-ILIAD/minivla-vq-libero90-prismatic`, `Stanford-ILIAD/minivla-vq-bridge-prismatic` | MIT; the base model Qwen2.5-0.5B has the Apache-2.0 license |
| VQ decoder of MiniVLA-VQ | `Stanford-ILIAD/pretrain_vq` | not stated |
| CEED-VLA | `chenpyyy/openvla-ac` | Apache-2.0; fine-tuned from OpenVLA-7B |

This repository uses the prompt format of VLA-0 but contains no code of <https://github.com/NVlabs/vla0>, which is
released under CC BY-NC 4.0.
