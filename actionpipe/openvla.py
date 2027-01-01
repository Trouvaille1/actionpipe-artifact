"""ActionPipe for OpenVLA."""

import numpy as np
import torch

from .pipeline import Pipeline

EMPTY_TOKEN = 29871  # OpenVLA appends this token to every prompt


def enable_actionpipe(vla, max_new_tokens=7, pipeline_class=Pipeline):
    """Replaces vla.predict_action() by greedy decoding in the pipeline. Other generation options are ignored.

    Each call runs one pipeline iteration and returns the action of the request submitted max_new_tokens - 1 calls
    earlier. The first max_new_tokens - 1 results are not valid, both at the start and after a change of the prompt
    length. With flush=True, a call runs its own request through all stages and returns the action of that request.
    """
    pipeline = pipeline_class(vla.language_model, max_new_tokens)

    @torch.inference_mode()
    def predict_action(input_ids, pixel_values, unnorm_key=None, flush=False, **kwargs):
        prefill = embed_inputs(vla, append_empty_token(input_ids), pixel_values)
        tokens = pipeline.flush(prefill) if flush else pipeline.step(prefill)
        return decode_actions(vla, tokens, unnorm_key)

    vla.predict_action = predict_action
    return vla


def append_empty_token(input_ids):
    if input_ids[0, -1] == EMPTY_TOKEN:
        return input_ids
    return torch.cat([input_ids, input_ids.new_tensor([[EMPTY_TOKEN]])], dim=1)


def embed_inputs(vla, input_ids, pixel_values):
    """Input embeddings of the LLM. The visual tokens follow the first text token."""
    patches = vla.projector(vla.vision_backbone(pixel_values))
    text = vla.get_input_embeddings()(input_ids)
    return torch.cat([text[:, :1], patches, text[:, 1:]], dim=1)


def decode_actions(vla, tokens, unnorm_key):
    """Converts tokens to un-normalized actions of shape (action_dim,), or (chunk, action_dim) for an action chunk."""
    action_dim = vla.get_action_dim(unnorm_key)
    chunk = len(tokens) // action_dim
    ids = tokens[: chunk * action_dim].view(chunk, action_dim).cpu().numpy()
    bins = np.clip(vla.vocab_size - ids - 1, 0, len(vla.bin_centers) - 1)
    actions = unnormalize(vla.bin_centers[bins], vla.get_action_stats(unnorm_key))
    return actions[0] if chunk == 1 else actions


def unnormalize(actions, stats):
    low, high = np.array(stats["q01"]), np.array(stats["q99"])
    mask = stats.get("mask", np.ones_like(low, dtype=bool))
    return np.where(mask, 0.5 * (actions + 1) * (high - low) + low, actions)
