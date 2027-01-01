"""Backends of FusedRoPEAndWriteKV and InPlaceKVShift.

cuda_ops:   ActionPipe
triton_ops: ActionFlow, the conference version, and the RMSNorm of all variants
torch_ops:  separate PyTorch operators
"""
