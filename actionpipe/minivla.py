"""MiniVLA-VQ and ActionPipe for it.

openvla-mini depends on an older version of Transformers, so its inference path is reimplemented here with timm and
Transformers. The released checkpoints are downloaded from the Hugging Face Hub.
"""

import json

import timm
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import nn
from torchvision.transforms import Compose, Resize
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .openvla import unnormalize
from .pipeline import Pipeline

RUNS = {
    "libero_90": {
        "repo": "Stanford-ILIAD/minivla-vq-libero90-prismatic",
        "checkpoint": "checkpoints/step-150000-epoch-67-loss=0.0934.pt",
        "vq": "pretrain_vq+mx-libero_90+fach-7+ng-7+nemb-128+nlatent-512",
    },
    "bridge_dataset": {
        "repo": "Stanford-ILIAD/minivla-vq-bridge-prismatic",
        "checkpoint": "checkpoints/step-362500-epoch-21-loss=0.2259.pt",
        "vq": "pretrain_modvq+mx-bridge_dataset+fach-7+ng-7+nemb-256+nlatent-512",
    },
}
VQ_REPO = "Stanford-ILIAD/pretrain_vq"
LLM = "Qwen/Qwen2.5-0.5B"
DINO = "vit_large_patch14_reg4_dinov2.lvd142m"
SIGLIP = "vit_so400m_patch14_siglip_224"
IMAGE_SIZE = 224
PROMPT = (
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nWhat action should the robot take to {}?<|im_end|>\n<|im_start|>assistant\n"
)


class MiniVLA(nn.Module):
    """DINOv2 and SigLIP vision encoders, a projector, Qwen2.5-0.5B, and a residual VQ action decoder."""

    def __init__(self, run="libero_90", attn_implementation="flash_attention_2", device="cuda"):
        super().__init__()
        repo, checkpoint, vq = RUNS[run]["repo"], RUNS[run]["checkpoint"], RUNS[run]["vq"]
        state = torch.load(hf_hub_download(repo, checkpoint), map_location="cpu", weights_only=True)["model"]
        with open(hf_hub_download(repo, "dataset_statistics.json")) as f:
            self.action_stats = json.load(f)[run]["action"]
        self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(LLM)
        self.tokenizer.add_tokens([f"<|extra_{i}|>" for i in range(256)])
        self.vocab_size = len(self.tokenizer)
        self.llm = AutoModelForCausalLM.from_config(
            AutoConfig.from_pretrained(LLM), torch_dtype=torch.bfloat16, attn_implementation=attn_implementation
        )
        self.llm.resize_token_embeddings(self.vocab_size, pad_to_multiple_of=64)
        self.llm.load_state_dict({k.removeprefix("llm."): v for k, v in state["llm_backbone"].items()})

        self.vision = nn.ModuleDict(
            {"dino_featurizer": vision_encoder(DINO), "siglip_featurizer": vision_encoder(SIGLIP)}
        )
        self.vision.load_state_dict(state["vision_backbone"])
        self.transforms = [image_transform(encoder) for encoder in self.vision.values()]
        vision_dim = sum(encoder.embed_dim for encoder in self.vision.values())
        llm_dim = self.llm.config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(vision_dim, 4 * vision_dim),
            nn.GELU(),
            nn.Linear(4 * vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )
        self.projector.load_state_dict({k.removeprefix("projector."): v for k, v in state["projector"].items()})
        self.vision.to(torch.bfloat16)
        self.projector.to(torch.bfloat16)
        self.to(self.device).eval()

        self.action_decoder = ActionDecoder(vq)
        self.num_tokens = self.action_decoder.num_codebooks

    def prepare_inputs(self, image, instruction):
        """image: PIL image."""
        input_ids = self.tokenizer(PROMPT.format(instruction.lower()), return_tensors="pt").input_ids
        pixel_values = [transform(image)[None].to(self.device) for transform in self.transforms]
        return {"input_ids": input_ids.to(self.device), "pixel_values": pixel_values}

    @torch.autocast("cuda", dtype=torch.bfloat16)
    def embed_inputs(self, input_ids, pixel_values):
        """Input embeddings of the LLM. The visual tokens follow the first text token."""
        features = [
            encoder.get_intermediate_layers(pixels, n=[len(encoder.blocks) - 2])[0]
            for encoder, pixels in zip(self.vision.values(), pixel_values)
        ]
        patches = self.projector(torch.cat(features, dim=-1))
        text = self.llm.get_input_embeddings()(input_ids)
        return torch.cat([text[:, :1], patches, text[:, 1:]], dim=1)

    @torch.inference_mode()
    def predict_action(self, input_ids, pixel_values):
        """Greedy decoding with Transformers. Returns the first action of the predicted chunk."""
        embeds = self.embed_inputs(input_ids, pixel_values)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = self.llm.generate(
                inputs_embeds=embeds,
                attention_mask=torch.ones(embeds.shape[:2], dtype=torch.long, device=self.device),
                max_new_tokens=self.num_tokens,
                do_sample=False,
                eos_token_id=None,  # always decodes num_tokens tokens
                pad_token_id=self.tokenizer.pad_token_id,
                logits_to_keep=0,  # openvla-mini computes the logits of the whole prompt
            )
        return self.decode_actions(tokens[0])

    def decode_actions(self, tokens):
        codes = self.vocab_size - 1 - tokens.cpu()  # the action tokens are the last ones of the vocabulary
        return unnormalize(self.action_decoder(codes)[0], self.action_stats)


def vision_encoder(name):
    return timm.create_model(name, pretrained=False, num_classes=0, img_size=IMAGE_SIZE)


def image_transform(encoder):
    config = {**timm.data.resolve_model_data_config(encoder), "input_size": (3, IMAGE_SIZE, IMAGE_SIZE)}
    resize, *others = timm.data.create_transform(**config, is_training=False).transforms
    return Compose([Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=resize.interpolation), *others])


class ActionDecoder:
    """Decodes one code per residual VQ codebook to a chunk of normalized actions. Runs on the CPU."""

    def __init__(self, run):
        with open(hf_hub_download(VQ_REPO, f"{run}/config.json")) as f:
            config = json.load(f)
        self.num_codebooks = config["vqvae_groups"]
        self.chunk_shape = (config["input_dim_h"], config["input_dim_w"])
        self.scale = config["act_scale"]

        state = torch.load(
            hf_hub_download(VQ_REPO, f"{run}/checkpoints/model.pt"), map_location="cpu", weights_only=True
        )
        self.codebooks = [state["vq_embedding"][f"layers.{i}._codebook.embed"][0] for i in range(self.num_codebooks)]
        decoder = state["decoder"]
        self.mlp = [(decoder[f"{name}.weight"], decoder[f"{name}.bias"]) for name in ("encoder.0", "encoder.2", "fc")]

    def __call__(self, codes):
        x = sum(book[code.clamp(0, len(book) - 1)] for book, code in zip(self.codebooks, codes))
        for weight, bias in self.mlp[:-1]:
            x = F.relu(F.linear(x, weight, bias))
        return (F.linear(x, *self.mlp[-1]) * self.scale).view(self.chunk_shape).numpy()


def enable_actionpipe(model):
    """Replaces model.predict_action() like openvla.enable_actionpipe(), with one stage per action token."""
    pipeline = Pipeline(model.llm, model.num_tokens)

    @torch.inference_mode()
    def predict_action(input_ids, pixel_values, flush=False):
        prefill = model.embed_inputs(input_ids, pixel_values)
        tokens = pipeline.flush(prefill) if flush else pipeline.step(prefill)
        return model.decode_actions(tokens)

    model.predict_action = predict_action
    return model
