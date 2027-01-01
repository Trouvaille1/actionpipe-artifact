"""The "Packing only" baseline of the ablation study.

It keeps the overheads of a straightforward implementation on purpose: every request has its own KV cache, every layer
concatenates the caches and uploads the sequence offsets, and every iteration allocates new caches.
"""

from itertools import accumulate

import torch
from flash_attn import flash_attn_varlen_func
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from .layers import PackedDecoderLayer
from .pipeline import Pipeline


class RequestCache:
    """KV cache of one request for one layer, with an update() like the static cache of Transformers."""

    def __init__(self, kv):
        self.k, self.v = kv[:, None]

    def update(self, k, v, position_ids):
        positions = position_ids.squeeze(0)
        self.k.index_copy_(1, positions, k.to(self.k.dtype))
        self.v.index_copy_(1, positions, v.to(self.v.dtype))
        return self.k, self.v


def upload_offsets(lengths, device):
    """The CPU waits here until the GPU has finished all previous kernels."""
    return torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32, device=device)


class PackingOnlyLayer(PackedDecoderLayer):
    def attention(self, q, k, v, caches, layout, rope):
        q, k = apply_rotary_pos_emb(q, k, *rope, unsqueeze_dim=1)
        k, v = k[None], v[None]
        cu_seqlens_q = upload_offsets(layout.q_lens, q.device)

        keys, values, start = [], [], 0
        for cache, position_ids in zip(caches, layout.positions[None].split(layout.q_lens, dim=1)):
            end = start + position_ids.shape[1]  # also the number of valid rows in the cache
            cached_k, cached_v = cache.update(k[:, start:end, :, :], v[:, start:end, :, :], position_ids)
            keys.append(cached_k[:, :end, :, :].squeeze(0))
            values.append(cached_v[:, :end, :, :].squeeze(0))
            start = end
        k, v = torch.cat(keys), torch.cat(values)

        cu_seqlens_k = upload_offsets(layout.kv_lens, q.device)
        return flash_attn_varlen_func(
            q, k, v, cu_seqlens_q, cu_seqlens_k, layout.max_seqlen_q, layout.max_seqlen_k, causal=True
        )


class PackingOnlyPipeline(Pipeline):
    def __init__(self, llm, num_stages):
        super().__init__(llm, num_stages)
        self.layers = [PackingOnlyLayer(layer, llm.config, ops=None) for layer in llm.model.layers]

    def allocate_rings(self):
        return [[self.new_cache() for _ in range(self.num_stages)] for _ in self.layers]

    def new_cache(self):
        return RequestCache(self.allocate_kv(self.layout.max_seqlen_k))

    def advance(self, ids):
        for caches in self.rings:
            caches.pop()
            caches.insert(0, self.new_cache())
        return super().advance(ids)
