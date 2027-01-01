"""VLA-0 on llama.cpp. third_party/README.md describes the build and the conversion of the model."""

import argparse
import base64
import io
import itertools
import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request

import numpy as np
from transformers import AutoTokenizer

from inputs import VLA0_TOKENS_PER_ACTION, random_image, vla0_instruction, vla0_prompt

PORT = 8089
URL = f"http://127.0.0.1:{PORT}"
LOG = "llama-server.log"
CONTEXT = 1024
IMAGE_MARKER = "<__media__>"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # ignores the proxy settings


def start_server(args):
    socket.create_server(("127.0.0.1", PORT)).close()  # fails if the port is in use
    command = [args.server, "-m", args.model, "--mmproj", args.mmproj, "--port", str(PORT), "-ngl", "999"]
    command += ["-c", str(CONTEXT), "-np", "1", "--cache-ram", "0", "--backend-sampling"]
    # the pixel limits of the VLA-0 processor, which turns a 224 x 224 image into 144 tokens
    command += ["--image-min-tokens", "128", "--image-max-tokens", "128"]
    with open(LOG, "w") as log:
        server = subprocess.Popen(command, env={**os.environ, "LLAMA_MEDIA_MARKER": IMAGE_MARKER}, stderr=log)
    while server.poll() is None:
        try:
            opener.open(f"{URL}/health")
            return server
        except urllib.error.URLError:
            time.sleep(1)
    raise RuntimeError(f"llama-server does not start, see {LOG}")


def request(prompt, num_tokens):
    """Returns the milliseconds that the server reports for the Prefill, including the image, and the Decode."""
    image = io.BytesIO()
    random_image().save(image, format="PNG")
    payload = {
        "prompt": {"prompt_string": prompt, "multimodal_data": [base64.b64encode(image.getvalue()).decode()]},
        "n_predict": num_tokens,
        "temperature": 0,
        "top_k": 1,
        "repeat_penalty": 1.05,
        "repeat_last_n": CONTEXT,
        "ignore_eos": True,
        "cache_prompt": False,
        "return_tokens": True,
    }
    query = urllib.request.Request(
        f"{URL}/completion", json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with opener.open(query) as response:
        result = json.load(response)
    assert len(result["tokens"]) == num_tokens
    return result["timings"]["prompt_ms"] + result["timings"]["predicted_ms"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="third_party/llama.cpp/build/bin/llama-server")
    parser.add_argument("--model", required=True, help="GGUF file of the LLM")
    parser.add_argument("--mmproj", required=True, help="GGUF file of the vision encoder")
    parser.add_argument("--prompt-tokens", type=int, nargs="+", default=[4])
    parser.add_argument("--action-tokens", type=int, nargs="+", default=[35])
    parser.add_argument("--requests", type=int, default=20)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained("ankgoyal/vla0-libero", subfolder="model_last")
    server = start_server(args)
    try:
        for S, I in itertools.product(args.action_tokens, args.prompt_tokens):
            prompt = vla0_prompt(S // VLA0_TOKENS_PER_ACTION, vla0_instruction(tokenizer, I), IMAGE_MARKER)
            times = np.array([request(prompt, S) for _ in range(5 + args.requests)][5:])
            result = f"{times.mean():.1f} ± {times.std():.1f} ms, {1e3 / times.mean():.2f} FPS"
            print(f"vla0 llama.cpp I={I} S={S}: {result}", flush=True)
    finally:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main()
