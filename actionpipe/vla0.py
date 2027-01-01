"""ActionPipe for VLA-0, which is based on Qwen2.5-VL."""

import torch
from transformers import LogitsProcessorList, RepetitionPenaltyLogitsProcessor

from .pipeline import Pipeline


class VLA0Pipeline(Pipeline):
    """Adds M-RoPE and the logits processors of generate()."""

    @torch.inference_mode()
    def step(self, prefill, input_ids, position_ids, logits_processor):
        """input_ids: (1, L_P), position_ids: (3, 1, L_P)."""
        self.prepare(prefill.shape[1])
        decode_positions = position_ids[..., -1:] + torch.arange(1, self.num_stages, device=position_ids.device)
        self.rope = self.rope_tables(torch.cat([position_ids, decode_positions], dim=-1))
        self.logits_processor = logits_processor
        self.prompts = torch.cat([input_ids, self.prompts[:-1]])
        self.tokens[0] = input_ids[0, 0]  # fills the tokens not generated yet with a token that is already penalized
        return super().step(prefill)

    def rope_tables(self, position_ids):
        # Merges the temporal, height and width tables into one row per token.
        like = torch.empty(0, dtype=self.llm.dtype, device=self.llm.device)
        tables = self.llm.model.rotary_emb(like, position_ids.expand(3, 1, -1))
        sections = self.llm.config.rope_scaling["mrope_section"] * 2
        return [torch.cat([m[i % 3] for i, m in enumerate(t[:, 0].split(sections, dim=-1))], dim=-1) for t in tables]

    def reset_tokens(self):
        super().reset_tokens()
        self.prompts = self.tokens.new_zeros(self.num_stages, self.layout.prefill_len)

    def select(self, logits):
        history = torch.cat([self.prompts, self.tokens], dim=1)
        return self.logits_processor(history, logits.float()).argmax(dim=-1)


def enable_actionpipe(model, max_new_tokens=35):
    """Replaces model.generate() by greedy decoding in the pipeline. Other generation options are ignored.

    Each call runs one pipeline iteration and returns the prompt followed by the tokens of the request submitted
    max_new_tokens - 1 calls earlier. The first max_new_tokens - 1 results are not valid, both at the start and after a
    change of the prompt length. With flush=True, a call runs its own request through all stages. A request always
    generates max_new_tokens tokens, also after an end-of-sequence token.
    """
    pipeline = VLA0Pipeline(model, max_new_tokens)
    penalty = RepetitionPenaltyLogitsProcessor(model.generation_config.repetition_penalty)

    @torch.inference_mode()
    def generate(input_ids, pixel_values, image_grid_thw, logits_processor=(), flush=False, **kwargs):
        prefill = embed_inputs(model, input_ids, pixel_values, image_grid_thw)
        position_ids, _ = model.get_rope_index(input_ids, image_grid_thw)
        run = pipeline.flush if flush else pipeline.step
        tokens = run(
            prefill,
            input_ids=input_ids,
            position_ids=position_ids,
            logits_processor=LogitsProcessorList([penalty, *logits_processor]),
        )
        return torch.cat([input_ids, tokens[None]], dim=1)

    model.generate = generate
    return model


def embed_inputs(model, input_ids, pixel_values, image_grid_thw):
    """Input embeddings of the LLM. The visual tokens replace the image placeholders of the prompt."""
    text = model.model.embed_tokens(input_ids)
    image = model.visual(pixel_values.to(model.dtype), grid_thw=image_grid_thw)
    return text.masked_scatter((input_ids == model.config.image_token_id)[..., None], image)
