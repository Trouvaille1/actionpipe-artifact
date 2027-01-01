import torch
from flash_attn import flash_attn_varlen_func

from .ops.triton_ops import rms_norm


class PackedDecoderLayer:
    """Runs a Llama or Qwen2 decoder layer on the packed tokens of all stages, with the weights of the model."""

    def __init__(self, layer, config, ops):
        self.layer = layer
        self.ops = ops
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads

    def __call__(self, x, ring, layout, rope):
        """x: (1, L_Q, D) Cross-Request State. ring: KV ring of this layer, updated in place."""
        attn, L = self.layer.self_attn, x.shape[1]
        h = rms_norm(x, self.layer.input_layernorm)
        q = attn.q_proj(h).view(L, -1, self.head_dim)
        k = attn.k_proj(h).view(L, self.num_kv_heads, self.head_dim)
        v = attn.v_proj(h).view(L, self.num_kv_heads, self.head_dim)
        x = x + attn.o_proj(self.attention(q, k, v, ring, layout, rope).view(1, L, -1))
        return x + self.layer.mlp(rms_norm(x, self.layer.post_attention_layernorm))

    def attention(self, q, k, v, ring, layout, rope):
        q_rot = torch.empty_like(q)
        self.ops.fused_rope_and_write_kv(q, k, v, q_rot, ring, *rope, layout)
        out = varlen_attention(q_rot, ring[0], ring[1], layout)
        self.ops.inplace_kv_shift(ring, layout)
        return out


def varlen_attention(q, k, v, layout):
    return flash_attn_varlen_func(
        q,
        k,
        v,
        layout.cu_seqlens_q,
        layout.cu_seqlens_k,
        layout.max_seqlen_q,
        layout.max_seqlen_k,
        causal=True,
    )
