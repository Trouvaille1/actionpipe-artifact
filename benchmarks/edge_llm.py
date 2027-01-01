"""VLA-0 on TensorRT Edge-LLM. third_party/README.md describes the installation and the engine build."""

import argparse
import io
import itertools
import time

import numpy as np
from transformers import AutoTokenizer

from inputs import VLA0_TOKENS_PER_ACTION, random_image, vla0_instruction, vla0_system_prompt

try:
    from tensorrt_edgellm import runtime

    edgellm, options = runtime.load(), {}
except ImportError:  # release 0.10.0 on AGX Orin
    import _edgellm_runtime as edgellm

    options = {"lora_weights_map": {}}


def new_request(system_prompt, instruction, num_tokens):
    # Release 0.12.0 caches the embeddings of an image, so every request has a new one.
    image = io.BytesIO()
    random_image().save(image, format="PNG")
    prompt = edgellm.Request(
        [
            edgellm.Message("system", [edgellm.MessageContent("text", system_prompt)]),
            edgellm.Message(
                "user", [edgellm.MessageContent("image", "image.png"), edgellm.MessageContent("text", instruction)]
            ),
        ]
    )
    prompt.image_buffers = [edgellm.load_image_from_bytes(image.getvalue())]
    request = edgellm.LLMGenerationRequest()
    request.requests = [prompt]
    request.temperature, request.top_k, request.top_p = 0.0, 1, 1.0
    request.max_generate_length = num_tokens
    request.apply_chat_template = request.add_generation_prompt = True
    if hasattr(request, "ignore_eos"):  # release 0.10.0 reads the environment variable EDGELLM_IGNORE_EOS
        request.ignore_eos = True
    return request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, help="output directory of the engine builder")
    parser.add_argument("--checkpoint", required=True, help="directory of the VLA-0 model")
    parser.add_argument("--prompt-tokens", type=int, nargs="+", default=[4])
    parser.add_argument("--action-tokens", type=int, nargs="+", default=[35])
    parser.add_argument("--requests", type=int, default=20)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    llm = edgellm.LLMRuntime(
        engine_dir=args.engine, multimodal_engine_dir=args.engine, checkpoint_dir=args.checkpoint, **options
    )
    assert llm.capture_decoding_cuda_graph() is not False
    for S, I in itertools.product(args.action_tokens, args.prompt_tokens):
        system_prompt = vla0_system_prompt(S // VLA0_TOKENS_PER_ACTION)
        instruction = vla0_instruction(tokenizer, I)
        times = []
        for _ in range(5 + args.requests):
            request = new_request(system_prompt, instruction, S)
            start = time.perf_counter()
            response = llm.handle_request(request)
            times.append(1e3 * (time.perf_counter() - start))
            assert len(response.output_ids[0]) == S
        times = np.array(times[5:])
        result = f"{times.mean():.1f} ± {times.std():.1f} ms, {1e3 / times.mean():.2f} FPS"
        print(f"vla0 edge-llm I={I} S={S}: {result}", flush=True)


if __name__ == "__main__":
    main()
