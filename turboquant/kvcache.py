"""TurboQuant V-cache rotation prep.

Decoding is the wall-clock bottleneck during generation, and decoding is
attention-heavy: every step reads the whole KV cache, so for long
contexts the cache dominates memory bandwidth. llama.cpp can quantize it
(`--cache-type-v q8_0|q4_0`, which needs flash attention: `-fa on`), but
raw V vectors have heavy-tailed channels that low-bit formats round badly.

rotate_kv_for_cache_quant(model) Hadamard-rotates each attention head's
value space offline:

    W_v : output axis, one block per head  → V is produced as V·H
    W_o : input axis,  one block per head  → absorbs the H again

Attention is linear in V, so softmax(QKᵀ/√d)·(V H)·(W_o H)ᵀ equals the
original output exactly (H Hᵀ = I), with no runtime support needed - but
the cache now holds Gaussianized V, which quantizes with less error. It
composes with apply_residual_rotation() (that one rotates the other axis
of the same matrices) and works with grouped-query attention, because
every head uses the same H.

Why not K too: llama.cpp caches K *after* RoPE. RoPE rotates channel
pairs by position-dependent angles and doesn't commute with a Hadamard
transform, so an offline rotation of W_q/W_k changes Q·Kᵀ. Rotating the
K cache needs an online transform after RoPE (as QuaRot does), which
plain llama.cpp doesn't have - so K is left alone here.
"""

from __future__ import annotations

import torch

from .hadamard import block_hadamard_inplace
from .turboquant import UnsupportedModelError, _attn, _attn_in_projs, _attn_o, _layers


def _largest_pow2_divisor(n: int) -> int:
    return n & -n


def _head_layout(model, layer) -> tuple[int | None, int | None, int]:
    """(num_heads, num_kv_heads, head_dim) from the config, else from the
    attention module (HF attention modules carry `head_dim`)."""
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "get_text_config"):
        cfg = cfg.get_text_config()
    n_heads = getattr(cfg, "num_attention_heads", None)
    n_kv = getattr(cfg, "num_key_value_heads", None) or n_heads
    head_dim = getattr(cfg, "head_dim", None) or getattr(_attn(layer), "head_dim", None)
    hidden = getattr(cfg, "hidden_size", None)
    if not head_dim and n_heads and hidden:
        head_dim = hidden // n_heads
    if not head_dim:
        raise UnsupportedModelError("can't determine the attention head_dim")
    return n_heads, n_kv, int(head_dim)


@torch.no_grad()
def rotate_kv_for_cache_quant(model, block_size: int | None = None) -> int:
    """Rotate every layer's V/O pair (see module docstring). Returns the
    block size used: by default the largest power of 2 dividing head_dim
    (head_dim itself for LLaMA-style models). A block must not straddle
    two heads, so an explicit block_size has to divide head_dim."""
    used = None
    for i, layer in enumerate(_layers(model)):
        n_heads, n_kv, head_dim = _head_layout(model, layer)
        blk = block_size or _largest_pow2_divisor(head_dim)
        if blk & (blk - 1) or head_dim % blk:
            raise ValueError(
                f"block_size {blk} must be a power of 2 that divides head_dim {head_dim}"
            )
        projs = _attn_in_projs(layer)
        if len(projs) == 3:
            v, rows = projs[2], slice(None)
        else:  # fused qkv_proj (Phi-3): rows are [q heads | k heads | v heads]
            v = projs[0]
            if not n_heads or not n_kv:
                raise UnsupportedModelError(f"layer {i}: fused qkv needs head counts in config")
            start = (n_heads + n_kv) * head_dim
            if v.weight.shape[0] != start + n_kv * head_dim:
                raise UnsupportedModelError(f"layer {i}: unexpected fused qkv shape")
            rows = slice(start, None)
        block_hadamard_inplace(v.weight.data[rows], axis=0, block=blk)
        if getattr(v, "bias", None) is not None:
            block_hadamard_inplace(v.bias.data[rows].view(1, -1), axis=-1, block=blk)
        block_hadamard_inplace(_attn_o(layer).weight.data, axis=-1, block=blk)
        used = blk
    if used is None:
        raise UnsupportedModelError("model has no transformer blocks")
    return used
