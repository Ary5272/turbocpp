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
of the same matrices).

With a seed, each KV head h gets its own randomized Hadamard H·D_h
(D_h = diag of seeded ±1 signs, fresh per layer and head). Under
grouped-query attention query head q reads KV head q // (n_heads / n_kv),
so W_o's input block for query head q must undo that head's D_h.

Why not K too: llama.cpp caches K *after* RoPE. RoPE rotates channel
pairs by position-dependent angles and doesn't commute with a Hadamard
transform, so an offline rotation of W_q/W_k changes Q·Kᵀ. Rotating the
K cache needs an online transform after RoPE (as QuaRot does) - so K is
left alone here.

Current llama.cpp does that online transform itself: since
ggml-org/llama.cpp#21038 it Hadamard-rotates a quantized K *and* V cache
at runtime, on by default (LLAMA_ATTN_ROT_DISABLE=1 turns it off). On
such builds this offline V rotation is counterproductive: the runtime
Hadamard lands on top of ours and the two cancel, leaving V unrotated.
SmolLM2-135M, f16 weights, q4_0 V cache, KLD vs an f16 cache: 0.0035
with either rotation alone, 0.0054 with neither, and 0.0054 with both.
Use it only with a llama.cpp that doesn't rotate the cache, or with
LLAMA_ATTN_ROT_DISABLE=1.
"""

from __future__ import annotations

import torch

from .hadamard import block_hadamard_inplace, random_signs
from .turboquant import UnsupportedModelError, _attn, _attn_in_projs, _attn_o, _layers

# random_signs() stream for layer i's V/O signs is (_VO_STREAM, i); the
# residual-stream signs use the root stream ().
_VO_STREAM = 1


def _largest_pow2_divisor(n: int) -> int:
    return n & -n


def _vo_signs(
    layer_idx: int, v_rows: int, o_cols: int, head_dim: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sign vectors for W_v's output rows (one D_h per KV head) and W_o's
    input columns (per query head: the D_h of the KV head it reads)."""
    if v_rows % head_dim or o_cols % head_dim:
        raise UnsupportedModelError(
            f"layer {layer_idx}: V/O widths {v_rows}/{o_cols} aren't multiples of "
            f"head_dim {head_dim}"
        )
    n_kv, n_heads = v_rows // head_dim, o_cols // head_dim
    if n_heads % n_kv:
        raise UnsupportedModelError(
            f"layer {layer_idx}: {n_heads} query heads don't split evenly over {n_kv} KV heads"
        )
    v = random_signs(v_rows, seed, stream=(_VO_STREAM, layer_idx)).view(n_kv, head_dim)
    # Query head q reads KV head q // group: HF's repeat_kv and llama.cpp's
    # GQA broadcast both lay the heads out this way.
    kv_of_q = torch.arange(n_heads) // (n_heads // n_kv)
    return v.reshape(-1), v[kv_of_q].reshape(-1)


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
def rotate_kv_for_cache_quant(model, block_size: int | None = None, seed: int | None = None) -> int:
    """Rotate every layer's V/O pair (see module docstring). Returns the
    block size used: by default the largest power of 2 dividing head_dim
    (head_dim itself for LLaMA-style models). A block must not straddle
    two heads, so an explicit block_size has to divide head_dim. `seed`
    selects randomized Hadamards (per layer and KV head); None, plain H."""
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
        o = _attn_o(layer)
        v_signs = o_signs = None
        if seed is not None:
            v_rows = v.weight.data[rows].shape[0]
            v_signs, o_signs = _vo_signs(i, v_rows, o.weight.shape[1], head_dim, seed)
        block_hadamard_inplace(v.weight.data[rows], axis=0, block=blk, signs=v_signs)
        if getattr(v, "bias", None) is not None:
            block_hadamard_inplace(v.bias.data[rows].view(1, -1), axis=-1, block=blk, signs=v_signs)
        block_hadamard_inplace(o.weight.data, axis=-1, block=blk, signs=o_signs)
        used = blk
    if used is None:
        raise UnsupportedModelError("model has no transformer blocks")
    return used
