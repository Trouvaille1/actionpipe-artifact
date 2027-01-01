import torch


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def fused_rope_and_write_kv(q, k, v, q_out, ring, cos, sin, layout):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    torch.add(q * cos, rotate_half(q) * sin, out=q_out)
    ring[0].index_copy_(0, layout.rows, k * cos + rotate_half(k) * sin)
    ring[1].index_copy_(0, layout.rows, v)


def inplace_kv_shift(ring, layout):
    for stage in reversed(range(layout.num_stages - 1)):
        src, dst = layout.bases[stage], layout.bases[stage + 1]
        n = layout.prefill_len if layout.window else layout.kv_lens[stage]
        ring[:, dst : dst + n].copy_(ring[:, src : src + n])
