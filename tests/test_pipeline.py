"""The pipelines against Transformers, on small models with random weights."""

import copy

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from actionpipe.jacobi import JacobiPipeline
from actionpipe.ops import cuda_ops, triton_ops
from actionpipe.packing_only import PackingOnlyPipeline
from actionpipe.pipeline import Pipeline
from actionpipe.vla0 import VLA0Pipeline

DEVICE = "cuda"
STAGES = 7
PREFILL = 40
# The weights are large enough for a wrong RoPE position to change the logits by more than 0.2.
SIZE = {"vocab_size": 64, "num_hidden_layers": 3, "intermediate_size": 1024, "initializer_range": 0.05}


def new_model(name):
    torch.manual_seed(0)
    if name == "llama":  # the shape of OpenVLA: as many KV heads as query heads
        model = LlamaForCausalLM(LlamaConfig(hidden_size=512, num_attention_heads=4, num_key_value_heads=4, **SIZE))
    elif name == "qwen2":  # MiniVLA: grouped-query attention, head dimension 64
        model = Qwen2ForCausalLM(Qwen2Config(hidden_size=384, num_attention_heads=6, num_key_value_heads=2, **SIZE))
    else:  # VLA-0: M-RoPE
        config = Qwen2_5_VLConfig(
            hidden_size=512,
            num_attention_heads=4,
            num_key_value_heads=2,
            rope_scaling={"type": "mrope", "mrope_section": [16, 24, 24]},
            vision_config={"depth": 1, "hidden_size": 64, "num_heads": 1, "out_hidden_size": 512},
            **SIZE,
        )
        model = Qwen2_5_VLForConditionalGeneration(config)
    return model.to(DEVICE, torch.bfloat16).eval()


def random_request(model):
    prompt = torch.randint(SIZE["vocab_size"], (1, PREFILL), device=DEVICE)
    return prompt, model.model.embed_tokens(prompt).detach()


def stage_logits(pipeline, tokens, *request, **kwargs):
    """Fills the pipeline with a request whose decoded tokens are given, and returns the logits of all stages."""
    logits = []
    pipeline.select = lambda x: logits.append(x) or tokens
    pipeline.flush(*request, **kwargs)
    return logits[-1].float()


@torch.inference_mode()
def expected_logits(model, tokens, prefill, **kwargs):
    embeds = torch.cat([prefill, model.model.embed_tokens(tokens[None, :-1])], dim=1)
    return copy.deepcopy(model).float()(inputs_embeds=embeds.float(), **kwargs).logits[0, PREFILL - 1 :]


@pytest.mark.parametrize("name", ["llama", "qwen2"])
@pytest.mark.parametrize("variant", ["cuda", "triton", "packing_only"])
def test_logits(name, variant):
    model = new_model(name)
    if variant == "packing_only":
        pipeline = PackingOnlyPipeline(model, STAGES)
    else:
        pipeline = Pipeline(model, STAGES, {"cuda": cuda_ops, "triton": triton_ops}[variant])
    tokens = torch.randint(SIZE["vocab_size"], (STAGES,), device=DEVICE)
    _, prefill = random_request(model)
    logits = stage_logits(pipeline, tokens, prefill)
    torch.testing.assert_close(logits, expected_logits(model, tokens, prefill), rtol=0, atol=0.2)


def test_logits_with_mrope():
    model = new_model("qwen2_5_vl")
    tokens = torch.randint(SIZE["vocab_size"], (STAGES,), device=DEVICE)
    prompt, prefill = random_request(model)
    position_ids = torch.randint(PREFILL, (3, 1, PREFILL + STAGES - 1), device=DEVICE)
    position_ids[..., PREFILL:] = position_ids[..., PREFILL - 1 : PREFILL] + torch.arange(1, STAGES, device=DEVICE)
    logits = stage_logits(
        VLA0Pipeline(model, STAGES),
        tokens,
        prefill,
        input_ids=prompt,
        position_ids=position_ids[..., :PREFILL],
        logits_processor=None,
    )
    torch.testing.assert_close(
        logits, expected_logits(model, tokens, prefill, position_ids=position_ids), rtol=0, atol=0.2
    )


def test_consecutive_requests():
    """The requests in flight do not affect each other."""
    model = new_model("llama")
    pipeline = Pipeline(model, STAGES)
    requests = [random_request(model)[1] for _ in range(3 * STAGES)]
    outputs = [pipeline.step(prefill) for prefill in requests]
    for prefill, tokens in zip(requests, outputs[STAGES - 1 :]):
        assert torch.equal(tokens, Pipeline(model, STAGES).flush(prefill))


def test_jacobi_converges_to_greedy_decoding():
    model = new_model("llama")
    prompt, prefill = random_request(model)
    tokens = JacobiPipeline(model, num_updates=8, window=8).flush(prefill, prompt_ids=prompt)
    assert torch.equal(tokens, Pipeline(model, 8).flush(prefill))
