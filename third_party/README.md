# Third-party projects

The submodules are pinned to the versions used in the paper, and `patches/` contains our changes to them. All commands
run from the root of this repository and in the ActionPipe environment unless stated otherwise.

| Submodule | Version | Used for |
| --- | --- | --- |
| `flash-attention` | 2.8.0.post2 | variable-length attention on AGX Orin |
| `llama.cpp` | v1.0.0 | inference engine baseline |
| `TensorRT-Edge-LLM` | v0.10.0 | inference engine baseline on AGX Orin |
| `CEED-VLA` | `abdfaef` | Jacobi decoding baseline |
| `LIBERO` | `8f1084e` | success rate |
| `SimplerEnv-OpenVLA` | `ccfe380` | success rate |

The two inference engines read the VLA-0 checkpoint from a local directory:

```bash
export MODEL=$(hf download ankgoyal/vla0-libero --include "model_last/*" --quiet)/model_last
```

## llama.cpp

Set `CMAKE_CUDA_ARCHITECTURES` to 87 on AGX Orin, 110 on AGX Thor and 120 on RTX 5090. Set `--outtype` of the vision
encoder (`--mmproj`) to the fastest type of the platform: f16 on AGX Orin, f32 on AGX Thor and bf16 on RTX 5090.

```bash
git submodule update --init third_party/llama.cpp
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=87 -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build third_party/llama.cpp/build --target llama-server -j 8

pip install sentencepiece
python third_party/llama.cpp/convert_hf_to_gguf.py $MODEL --outtype bf16 --outfile vla0.gguf
python third_party/llama.cpp/convert_hf_to_gguf.py $MODEL --mmproj --outtype f16 --outfile mmproj-vla0.gguf
python benchmarks/llama_cpp.py --model vla0.gguf --mmproj mmproj-vla0.gguf
```

## TensorRT Edge-LLM

On AGX Thor and RTX 5090, install release 0.12.0 in its own environment and build the engine there. It uses the TensorRT
bindings of the system Python, which are part of JetPack on AGX Thor. The RTX 5090 needs Ubuntu 24.04, driver 595 or
later, CUDA 13.2 and TensorRT 10.16.0.

```bash
/usr/bin/python3 -m venv --system-site-packages edgellm && source edgellm/bin/activate
pip install "tensorrt-edgellm[runtime,builder]==0.12.0" pillow
python -m tensorrt_edgellm.builder.cli --model-dir $MODEL --engine-dir vla0-engine --max-batch-size 1 \
    --max-input-len 384 --max-kv-cache-capacity 640 \
    --min-image-tokens 128 --max-image-tokens 144 --max-image-tokens-per-image 144
python benchmarks/edge_llm.py --engine vla0-engine --checkpoint $MODEL
```

JetPack 6.2 on AGX Orin needs release 0.10.0 built from source. Its attention kernels for CUDA 12 are generated in a
separate environment:

```bash
git submodule update --init --recursive third_party/TensorRT-Edge-LLM
cd third_party/TensorRT-Edge-LLM
git apply ../patches/TensorRT-Edge-LLM.patch

python3 -m venv cutedsl
cutedsl/bin/pip install nvidia-cutlass-dsl==4.6.1 cupy-cuda12x==12.3.0 "cuda-python>=12.8,<13"
cutedsl/bin/python kernelSrcs/build_cutedsl.py --kernels fmha --gpu_arch sm_87 --arch aarch64 --cuda-version 12 \
    --output_dir cpp/kernels/cuteDSLArtifact

/usr/bin/python3 -m venv --system-site-packages venv && source venv/bin/activate   # with JetPack's TensorRT bindings
pip install numpy==1.26.4 pybind11==3.0.4 transformers==5.14.1 jinja2 pillow cuda-python==12.6.2.post1
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTRT_PACKAGE_DIR=/usr -DEMBEDDED_TARGET=jetson-orin \
    -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64_linux_toolchain.cmake -DCUDA_CTK_VERSION=12.6 \
    -DCUTE_DSL_ARTIFACT_TAG=sm_87 -DENABLE_CUTE_DSL=fmha -DBUILD_PYTHON_BINDINGS=ON \
    -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build build -j 8

export EDGELLM_PLUGIN_PATH=$PWD/build/libNvInfer_edgellm_plugin.so EDGELLM_IGNORE_EOS=1 PYTHONPATH=$PWD/build/pybind
python -m experimental.builder --model-dir $MODEL --engine-dir ../../vla0-engine --plugin-path $EDGELLM_PLUGIN_PATH \
    --max-batch-size 1 --max-input-len 384 --max-kv-cache-capacity 640 \
    --min-image-tokens 128 --max-image-tokens 144 --max-image-tokens-per-image 144
cd ../..
python benchmarks/edge_llm.py --engine vla0-engine --checkpoint $MODEL
```

## CEED-VLA

CEED-VLA needs Transformers 4.40.1. Install it in a copy of the ActionPipe environment:

```bash
git submodule update --init third_party/CEED-VLA
pip install transformers==4.40.1 tokenizers==0.19.1
python benchmarks/jacobi.py --system ceed-vla
```

## LIBERO

```bash
git submodule update --init third_party/LIBERO
git -C third_party/LIBERO apply ../patches/LIBERO.patch
pip install --no-deps --no-build-isolation --config-settings editable_mode=compat -e third_party/LIBERO
pip install "numpy<2" robosuite==1.4.1 mujoco==3.3.2 bddl==1.0.1 gym==0.25.2 easydict cloudpickle future matplotlib
pip install tensorflow   # OpenVLA only

export MUJOCO_GL=egl
python benchmarks/libero_eval.py --model openvla --suite libero_spatial --system actionpipe
```

LIBERO asks for the path of its datasets when it is imported for the first time. The evaluation does not use them, so
the answer can be `n`.

## SimplerEnv

SimplerEnv needs an x86_64 machine with Python 3.10 and ffmpeg. Install ActionPipe first. Our patch adds the policies
`openvla-actionpipe`, `minivla` and `minivla-actionpipe` to the evaluation of SimplerEnv:

```bash
git submodule update --init --recursive third_party/SimplerEnv-OpenVLA
cd third_party/SimplerEnv-OpenVLA
git apply ../patches/SimplerEnv-OpenVLA.patch
pip install "numpy<2" "setuptools<81" "pandas<3" gymnasium==0.29.1 tensorflow-cpu==2.15.0 mediapy==1.2.0 \
    matplotlib -e ManiSkill2_real2sim -e .

export PYTHONPATH=../../benchmarks
# Google Robot
bash scripts/pick_coke_can_visual_matching.sh openvla/openvla-7b openvla-actionpipe 0 results/openvla-actionpipe 0
python tools/calc_metrics_evaluation_videos.py --log-dir-root results/openvla-actionpipe
# WidowX
bash scripts/bridge.sh minivla-vq-bridge minivla-actionpipe 0 results/minivla-actionpipe 0
python tools/calc_metrics_evaluation_videos.py --log-dir-root results/minivla-actionpipe
```

The arguments of the scripts are the checkpoint, the policy, an unused value, the output directory and the GPU. Use one
output directory for each policy. The policy `openvla` is the Hugging Face baseline of `openvla-actionpipe`. The Google
Robot results of the paper are the averages over the `pick_coke_can`, `move_near` and `drawer` scripts.

## bitsandbytes

`--quantize int8` and `--quantize int4` need bitsandbytes 0.48.0. On AGX Orin, build it from source with the CMake
option `-DCOMPUTE_BACKEND=cuda`.
