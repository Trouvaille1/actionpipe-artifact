"""The benchmarked models behind one interface.

configure() sets the system and the token counts, new_inputs() preprocesses a random image, and run() processes one
request. The system "hf" is greedy decoding with Hugging Face Transformers and FlashAttention-2.
"""

from pathlib import Path

import torch
import transformers
from huggingface_hub import snapshot_download
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from actionpipe import minivla, openvla, vla0
from actionpipe.packing_only import PackingOnlyPipeline
from actionpipe.pipeline import Pipeline
from inputs import VLA0_TOKENS_PER_ACTION, random_image, vla0_instruction, vla0_prompt

OPENVLA = "openvla/openvla-7b"
OPENVLA_PROMPT = "In: What action should the robot take to put spoon on towel?\nOut:"

QUANTIZATION = {
    "bf16": None,
    "int8": {"load_in_8bit": True},
    "int4": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16},
}


def load_openvla(checkpoint=OPENVLA, quantize="bf16", model_class=None):
    """Loads OpenVLA-7B or another checkpoint with its architecture."""
    if model_class is None:
        model_class = get_class_from_dynamic_module("modeling_prismatic.OpenVLAForActionPrediction", OPENVLA)
    quantization = QUANTIZATION[quantize]
    model = model_class.from_pretrained(
        checkpoint,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        low_cpu_mem_usage=True,
        quantization_config=quantization and transformers.BitsAndBytesConfig(**quantization),
    )
    return model if quantization else model.to("cuda")


def generate(model, inputs, num_tokens):
    """Greedy decoding of exactly num_tokens tokens."""
    outputs = model.generate(**inputs, max_new_tokens=num_tokens, do_sample=False, eos_token_id=None)
    return outputs[0, -num_tokens:]


class OpenVLA:
    prompt_tokens, action_tokens = 16, 7

    def __init__(self, checkpoint=OPENVLA, quantize="bf16", unnorm_key="bridge_orig", model_class=None):
        self.model = load_openvla(checkpoint, quantize, model_class)
        self.processor = transformers.AutoProcessor.from_pretrained(OPENVLA, trust_remote_code=True)
        self.unnorm_key = unnorm_key

    def configure(self, system, prompt_tokens, action_tokens):
        """prompt_tokens: the prompt is truncated or padded to this length, or kept if None."""
        ids = self.processor.tokenizer(OPENVLA_PROMPT + " continue." * (prompt_tokens or 0)).input_ids[:prompt_tokens]
        self.input_ids = torch.tensor([ids + [openvla.EMPTY_TOKEN]], device="cuda")
        self.action_tokens = action_tokens
        self.pipelined = system != "hf"
        if self.pipelined:
            pipeline_class = PackingOnlyPipeline if system == "packing_only" else Pipeline
            openvla.enable_actionpipe(self.model, action_tokens, pipeline_class)

    def new_inputs(self):
        pixel_values = self.processor.image_processor(random_image(), return_tensors="pt")["pixel_values"]
        return {
            "input_ids": self.input_ids,
            "attention_mask": torch.ones_like(self.input_ids),
            "pixel_values": pixel_values.to("cuda", torch.bfloat16),
        }

    def run(self, inputs):
        if self.pipelined:
            return self.model.predict_action(**inputs, unnorm_key=self.unnorm_key)
        tokens = generate(self.model, inputs, self.action_tokens)
        return openvla.decode_actions(self.model, tokens, self.unnorm_key)


class VLA0:
    prompt_tokens, action_tokens = 4, VLA0_TOKENS_PER_ACTION

    def __init__(self):
        checkpoint = Path(snapshot_download("ankgoyal/vla0-libero", allow_patterns="model_last/*"), "model_last")
        self.model = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained(
            checkpoint, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        ).to("cuda")
        self.processor = transformers.AutoProcessor.from_pretrained(checkpoint)

    def configure(self, system, prompt_tokens, action_tokens):
        """prompt_tokens: length of the instruction."""
        self.action_tokens = action_tokens
        instruction = vla0_instruction(self.processor.tokenizer, prompt_tokens)
        self.prompt = vla0_prompt(self.action_tokens // VLA0_TOKENS_PER_ACTION, instruction)
        if system == "actionpipe":
            vla0.enable_actionpipe(self.model, self.action_tokens)

    def new_inputs(self):
        return self.processor(text=[self.prompt], images=[random_image()], return_tensors="pt").to("cuda")

    def run(self, inputs):
        return generate(self.model, inputs, self.action_tokens)


class MiniVLA:
    prompt_tokens, action_tokens = None, 7

    def __init__(self):
        self.model = minivla.MiniVLA("libero_90")

    def configure(self, system, prompt_tokens, action_tokens):
        """The token counts of MiniVLA are fixed."""
        if system == "actionpipe":
            minivla.enable_actionpipe(self.model)

    def new_inputs(self):
        return self.model.prepare_inputs(random_image(), "put the black bowl on the plate")

    def run(self, inputs):
        return self.model.predict_action(**inputs)


WORKLOADS = {"openvla": OpenVLA, "vla0": VLA0, "minivla": MiniVLA}
