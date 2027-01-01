"""ActionPipe-Jacobi: the Jacobi decoding of CEED-VLA in the pipeline."""

import torch

from .openvla import append_empty_token, decode_actions, embed_inputs
from .pipeline import Pipeline


class JacobiPipeline(Pipeline):
    """Stage 0 is the Prefill, and every other stage updates a window of tokens once."""

    def __init__(self, llm, num_updates, window):
        super().__init__(llm, num_updates + 1)
        self.window = window

    @torch.inference_mode()
    def step(self, prefill, prompt_ids):
        self.prompt_ids = prompt_ids[0]
        return super().step(prefill)

    def reset_tokens(self):
        self.windows = torch.zeros(self.num_stages - 1, self.window, dtype=torch.long, device=self.llm.device)
        self.decode_ids = self.windows.flatten()

    def advance(self, ids):
        # A new window holds the first token and random prompt tokens as guesses of the others.
        indices = torch.randint(len(self.prompt_ids), (self.window - 1,), device=ids.device)
        new = torch.cat([ids[:1], self.prompt_ids[indices]])
        # The prediction at position j of a window is its token j + 1.
        predictions = ids[1:].view(-1, self.window)
        updated = torch.cat([self.windows[:, :1], predictions[:, :-1]], dim=1)
        self.windows = torch.cat([new[None], updated[:-1]])
        self.decode_ids = self.windows.flatten()
        return updated[-1]


def enable_actionpipe(vla, num_updates=22, window=22):
    """Replaces vla.predict_action() of an OpenVLA model, like openvla.enable_actionpipe().

    num_updates is the iteration budget m and window is J in the paper. A call returns the action of the request
    submitted num_updates calls earlier.
    """
    pipeline = JacobiPipeline(vla.language_model, num_updates, window)

    @torch.inference_mode()
    def predict_action(input_ids, pixel_values, unnorm_key=None, flush=False, **kwargs):
        input_ids = append_empty_token(input_ids)
        prefill = embed_inputs(vla, input_ids, pixel_values)
        run = pipeline.flush if flush else pipeline.step
        return decode_actions(vla, run(prefill, prompt_ids=input_ids), unnorm_key)

    vla.predict_action = predict_action
    return vla
