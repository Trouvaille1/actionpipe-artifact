from functools import cached_property
from itertools import accumulate

import torch


class RingLayout:
    """Layout of the Unified KV Ring Buffer for one prefill length L_P.

    The slot of stage 0 holds the L_P prefill rows. The slot of stage s >= 1 holds L_P + s rows in autoregressive
    decoding (window = 0) and L_P + window rows in Jacobi decoding.
    """

    def __init__(self, prefill_len, num_stages, window=0, device="cuda"):
        self.prefill_len = prefill_len
        self.num_stages = num_stages
        self.window = window
        self.device = device

        # query tokens and KV rows of each stage
        self.q_lens = [prefill_len] + [window or 1] * (num_stages - 1)
        self.kv_lens = [prefill_len] + [prefill_len + (window or s) for s in range(1, num_stages)]
        self.bases = list(accumulate(self.kv_lens, initial=0))
        self.num_rows = self.bases[-1]

        # sequence offsets of the variable-length attention
        self.cu_seqlens_q = torch.tensor(list(accumulate(self.q_lens, initial=0)), dtype=torch.int32, device=device)
        self.cu_seqlens_k = torch.tensor(self.bases, dtype=torch.int32, device=device)
        self.max_seqlen_q = max(self.q_lens)
        self.max_seqlen_k = max(self.kv_lens)

    # The tokens of a stage are the last ones of its sequence.

    @cached_property
    def positions(self):
        """RoPE position of each packed token."""
        positions = [kv - q + i for q, kv in zip(self.q_lens, self.kv_lens) for i in range(q)]
        return torch.tensor(positions, device=self.device)

    @cached_property
    def rows(self):
        """Ring row that each packed token is written to."""
        rows = [base + kv - q + i for q, kv, base in zip(self.q_lens, self.kv_lens, self.bases) for i in range(q)]
        return torch.tensor(rows, device=self.device)
