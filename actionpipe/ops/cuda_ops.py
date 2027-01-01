from .. import _kv_ops


def fused_rope_and_write_kv(q, k, v, q_out, ring, cos, sin, layout):
    """Applies RoPE to q and k, and writes k and v into the ring.

    q, q_out: (tokens, heads, head_dim), k, v: (tokens, kv_heads, head_dim), ring: (2, rows, kv_heads, head_dim),
    cos, sin: (tokens, head_dim).
    """
    _kv_ops.fused_rope_and_write_kv(
        q, k, v, q_out, ring, cos, sin, layout.prefill_len, layout.num_stages, layout.window
    )


def inplace_kv_shift(ring, layout):
    """Moves the KV data of every stage to the slot of the next stage."""
    _kv_ops.inplace_kv_shift(ring, layout.prefill_len, layout.num_stages, layout.window)
