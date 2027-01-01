import torch

from .layers import PackedDecoderLayer
from .ops import cuda_ops
from .ring import RingLayout


class Pipeline:
    """Cross-request pipeline over the LLM of a VLA model, with one stage per action token.

    Each call of step() packs the Prefill of a new request with one Decode token of every earlier request in flight, and
    returns the tokens of the request submitted num_stages - 1 calls earlier. The first num_stages - 1 results are not
    valid, both at the start and after a change of the prefill length.
    """

    window = 0  # tokens per Jacobi stage

    def __init__(self, llm, num_stages, ops=cuda_ops):
        self.llm = llm
        self.num_stages = num_stages
        self.layers = [PackedDecoderLayer(layer, llm.config, ops) for layer in llm.model.layers]
        self.rings = None

    @torch.inference_mode()
    def step(self, prefill):
        """Runs one iteration. prefill: (1, L_P, D) input embeddings of the new request."""
        prefill_len = prefill.shape[1]
        self.prepare(prefill_len)

        model = self.llm.model
        x = torch.cat([prefill, model.embed_tokens(self.decode_ids[None])], dim=1)
        for layer, ring in zip(self.layers, self.rings):
            x = layer(x, ring, self.layout, self.rope)
        logits = self.llm.lm_head(model.norm(x[:, prefill_len - 1 :]))[0]
        return self.advance(self.select(logits))

    def flush(self, prefill, **kwargs):
        """Returns the tokens of this request by submitting it once per stage."""
        for _ in range(self.num_stages):
            tokens = self.step(prefill, **kwargs)
        return tokens

    def prepare(self, prefill_len):
        """Allocates an empty pipeline when the prefill length changes."""
        if self.rings is not None and self.layout.prefill_len == prefill_len:
            return
        self.rings = None
        torch.cuda.empty_cache()  # frees the rings of the previous prefill length
        self.layout = RingLayout(prefill_len, self.num_stages, self.window, self.llm.device)
        self.rope = self.rope_tables(self.layout.positions[None])
        self.rings = self.allocate_rings()
        self.reset_tokens()

    def rope_tables(self, position_ids):
        """Returns the cos and sin tables with one row per packed token."""
        like = torch.empty(0, dtype=self.llm.dtype, device=self.llm.device)
        cos, sin = self.llm.model.rotary_emb(like, position_ids)
        return cos[0], sin[0]

    def allocate_rings(self):
        return [self.allocate_kv(self.layout.num_rows) for _ in self.layers]

    def allocate_kv(self, rows):
        config = self.llm.config
        shape = (2, rows, config.num_key_value_heads, config.hidden_size // config.num_attention_heads)
        return torch.zeros(shape, dtype=self.llm.dtype, device=self.llm.device)

    def reset_tokens(self):
        # Partial action sequence buffer: row s holds the s tokens that the request at stage s has generated.
        self.tokens = torch.zeros(self.num_stages, self.num_stages, dtype=torch.long, device=self.llm.device)
        self.decode_ids = self.tokens.new_zeros(self.num_stages - 1)

    def select(self, logits):
        """Greedy decoding. logits: (tokens, vocab_size)."""
        return logits.argmax(dim=-1)

    def advance(self, ids):
        """Appends one token to every request, removes the finished request and moves the others to the next stage."""
        self.tokens.diagonal().copy_(ids)
        finished = self.tokens[-1]
        self.tokens = self.tokens.roll(1, dims=0)
        self.decode_ids = ids[:-1]
        return finished
