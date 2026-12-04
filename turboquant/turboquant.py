"""Offline TurboQuant preprocessor for LLaMA-architecture HF models.

Public entry point: rotate_llama_model(model, block_size=128).

Implementation walks the model two passes:

  1. fuse_norms_into_next():
       Each RMSNorm has a per-channel γ. We absorb γ into the FOLLOWING
       linear's input columns and then set γ ← 1. After this, every
       RMSNorm is "vanilla" (just x / ||x||) and is rotation-equivariant
       — i.e. H · norm(x) = norm(H · x). Necessary because RMSNorm with
       γ ≠ 1 is NOT equivariant under non-diagonal rotations.

  2. apply_residual_rotation():
       Walk every linear that reads from or writes to the residual stream
       and apply Hadamard rotation in pairs:
         - W_q / W_k / W_v / W_gate / W_up : input axis  (post-mul Hᵀ)
         - W_o (attn output) / W_down       : output axis (pre-mul H)
         - tok_embed.weight                 : output axis (pre-mul H)
         - lm_head.weight                   : input axis  (post-mul Hᵀ)
       The two rotations cancel through the residual stream, so model
       output is unchanged up to float rounding. Quantization error drops
       because the rotated weights see a near-Gaussian input distribution
       at quantize time.

Tied input/output embeddings are untied first: the final norm's γ gets
fused into lm_head (so it can no longer equal the embedding matrix), and
rotating a shared tensor from both sides would cancel the rotation.

Result: a rotated state_dict that you can save and feed straight into
llama.cpp's convert_hf_to_gguf.py + llama-quantize. NO inference-time
changes, NO custom GGML type required.

Supported: pre-RMSNorm decoders with a gated MLP - LLaMA 1/2/3, Mistral,
Qwen2/2.5/3, Phi-3 (fused qkv/gate_up projections), SmolLM, TinyLlama and
other LLaMA-shaped models. Refused with an explanation: Gemma (its RMSNorm
scales by 1 + w, and llama.cpp always ties its lm_head), post-norm /
sandwich-norm blocks (Gemma 2/3, OLMo 2), LayerNorm models (mean-centring
isn't rotation-equivariant) and mixture-of-experts layers.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

from .hadamard import block_hadamard_inplace, random_signs


class UnsupportedModelError(ValueError):
    """The model's layout can't be rotated without changing its outputs."""


# ---------------------------------------------------------------------------
# Helpers to find pieces of a HF LLaMA / Mistral / Qwen-2 model.
# We use duck-typing on attribute names rather than isinstance checks so
# the function works across HF transformer revisions.
# ---------------------------------------------------------------------------
def _layers(model) -> Iterable:
    """Yield each transformer block."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise RuntimeError("unknown architecture (cannot find transformer blocks)")


def _norm_input_attn(layer):
    return (
        getattr(layer, "input_layernorm", None)
        or getattr(layer, "ln_1", None)
        or getattr(layer, "attention_norm", None)
    )


def _norm_post_attn(layer):
    return (
        getattr(layer, "post_attention_layernorm", None)
        or getattr(layer, "ln_2", None)
        or getattr(layer, "ffn_norm", None)
    )


def _attn(layer):
    return layer.self_attn if hasattr(layer, "self_attn") else layer.attention


def _attn_in_projs(layer) -> list:
    """Linears that read the (normed) residual stream inside attention:
    q/k/v, or a single fused qkv_proj (Phi-3)."""
    a = _attn(layer)
    if hasattr(a, "q_proj"):
        return [a.q_proj, a.k_proj, a.v_proj]
    if hasattr(a, "qkv_proj"):
        return [a.qkv_proj]
    return [a.wq, a.wk, a.wv]  # LLaMA-1 reference names


def _attn_qkv(layer):
    """Back-compat alias: the q/k/v projection modules (fused models
    return a 1-tuple)."""
    return tuple(_attn_in_projs(layer))


def _attn_o(layer):
    a = _attn(layer)
    return a.o_proj if hasattr(a, "o_proj") else a.wo


def _mlp(layer):
    return layer.mlp if hasattr(layer, "mlp") else layer.feed_forward


def _ffn_in_projs(layer) -> list:
    """Linears that read the residual stream inside the MLP: gate/up, or a
    single fused gate_up_proj (Phi-3)."""
    m = _mlp(layer)
    if hasattr(m, "gate_proj") and hasattr(m, "up_proj"):
        return [m.gate_proj, m.up_proj]
    if hasattr(m, "gate_up_proj"):
        return [m.gate_up_proj]
    return [m.w1, m.w3]  # LLaMA-1 names


def _ffn_gate_up(layer):
    """Back-compat alias for _ffn_in_projs()."""
    return tuple(_ffn_in_projs(layer))


def _ffn_down(layer):
    m = _mlp(layer)
    return m.down_proj if hasattr(m, "down_proj") else m.w2


def _embed_tokens(model):
    emb = getattr(getattr(model, "model", None), "embed_tokens", None)
    if emb is None and hasattr(model, "get_input_embeddings"):
        try:
            emb = model.get_input_embeddings()
        except (NotImplementedError, AttributeError):
            emb = None
    return emb


def _lm_head(model):
    head = getattr(model, "lm_head", None)
    if head is None and hasattr(model, "get_output_embeddings"):
        try:
            head = model.get_output_embeddings()
        except (NotImplementedError, AttributeError):
            head = None
    return head


def _final_norm(model):
    return getattr(getattr(model, "model", None), "norm", None) or getattr(
        model, "final_layer_norm", None
    )


# ---------------------------------------------------------------------------
# Guard rails
# ---------------------------------------------------------------------------
def _is_rms_norm(norm) -> bool:
    name = type(norm).__name__.lower()
    if "layernorm" in name and "rms" not in name:
        return False  # mean-centring LayerNorm
    return getattr(norm, "bias", None) is None


def check_supported(model) -> None:
    """Raise UnsupportedModelError unless rotate_llama_model() preserves
    this model's outputs (and llama.cpp can load the result)."""
    cfg = getattr(model, "config", None)
    model_type = str(getattr(cfg, "model_type", "") or "").lower()
    if model_type.startswith("gemma"):
        raise UnsupportedModelError(
            f"{model_type}: Gemma's RMSNorm scales by (1 + w), Gemma 2/3 add post-sublayer "
            "norms, and llama.cpp always ties Gemma's lm_head to the embeddings - none of "
            "which survives a residual-stream rotation"
        )
    try:
        layers = list(_layers(model))
    except RuntimeError as e:
        raise UnsupportedModelError(str(e)) from None
    if not layers:
        raise UnsupportedModelError("model has no transformer blocks")
    for i, layer in enumerate(layers):
        if hasattr(layer, "pre_feedforward_layernorm") or hasattr(
            layer, "post_feedforward_layernorm"
        ):
            raise UnsupportedModelError(
                f"layer {i} normalizes sublayer outputs (post/sandwich norm, e.g. Gemma 2/3, "
                "OLMo 2); only pre-norm blocks can be rotated offline"
            )
        if hasattr(layer, "block_sparse_moe") or hasattr(_mlp(layer), "experts"):
            raise UnsupportedModelError(
                f"layer {i} is a mixture-of-experts block; MoE rotation isn't implemented"
            )
        for label, norm in (
            ("input", _norm_input_attn(layer)),
            ("post-attention", _norm_post_attn(layer)),
        ):
            if norm is None:
                raise UnsupportedModelError(f"layer {i}: no {label} norm found")
            if not _is_rms_norm(norm):
                raise UnsupportedModelError(
                    f"layer {i}: {type(norm).__name__} is a mean-centring LayerNorm, which "
                    "isn't rotation-equivariant; only RMSNorm models are supported"
                )
        try:
            _attn_in_projs(layer), _attn_o(layer), _ffn_in_projs(layer), _ffn_down(layer)
        except AttributeError as e:
            raise UnsupportedModelError(f"layer {i}: unrecognized block layout ({e})") from None
    norm = _final_norm(model)
    if norm is not None and not _is_rms_norm(norm):
        raise UnsupportedModelError(f"final norm {type(norm).__name__} isn't an RMSNorm")
    if _embed_tokens(model) is None:
        raise UnsupportedModelError("couldn't find the token embedding")


@torch.no_grad()
def untie_lm_head(model) -> bool:
    """Give lm_head its own copy of a tied embedding matrix. Returns True
    if it was tied. Also flips config.tie_word_embeddings so save /
    reload / convert_hf_to_gguf.py keep them separate."""
    emb, head = _embed_tokens(model), _lm_head(model)
    if emb is None or head is None or getattr(head, "weight", None) is None:
        return False
    if head.weight is not emb.weight and head.weight.data_ptr() != emb.weight.data_ptr():
        return False
    head.weight = torch.nn.Parameter(
        emb.weight.detach().clone(), requires_grad=emb.weight.requires_grad
    )
    cfg = getattr(model, "config", None)
    if cfg is not None:
        cfg.tie_word_embeddings = False
        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else None
        if text_cfg is not None and text_cfg is not cfg:
            text_cfg.tie_word_embeddings = False
    return True


# ---------------------------------------------------------------------------
# Pass 1 — fuse RMSNorm γ into the following linear.
#
# For y = (γ ⊙ norm(x)) → linear(y) = W (γ ⊙ norm(x)) = (W diag(γ)) norm(x).
# So we set W ← W diag(γ) (i.e. multiply each column j by γ[j]) and γ ← 1.
# ---------------------------------------------------------------------------
@torch.no_grad()
def fuse_norms_into_next(model) -> None:
    # The final norm's γ goes into lm_head; a tied embedding would get it too.
    untie_lm_head(model)
    for layer in _layers(model):
        norm1 = _norm_input_attn(layer)
        if norm1 is not None and getattr(norm1, "weight", None) is not None:
            g = norm1.weight.data
            for w in _attn_in_projs(layer):
                w.weight.data.mul_(g)  # broadcast on input dim
            norm1.weight.data.fill_(1.0)

        norm2 = _norm_post_attn(layer)
        if norm2 is not None and getattr(norm2, "weight", None) is not None:
            g = norm2.weight.data
            for w in _ffn_in_projs(layer):
                w.weight.data.mul_(g)
            norm2.weight.data.fill_(1.0)

    # Final norm before lm_head (if present).
    final_norm = _final_norm(model)
    lm_head = _lm_head(model)
    if (
        final_norm is not None
        and lm_head is not None
        and getattr(final_norm, "weight", None) is not None
    ):
        g = final_norm.weight.data
        lm_head.weight.data.mul_(g)
        final_norm.weight.data.fill_(1.0)


# ---------------------------------------------------------------------------
# Pass 2 — block-Hadamard rotate the residual stream.
#
# After Pass 1, RMSNorm is rotation-equivariant. We rotate every weight
# that reads from or writes to the residual stream:
#
#   producers (write):  tok_embed (output axis), W_o (out), W_down (out)
#   consumers (read):   W_q/k/v (in), W_gate/up (in), lm_head (in)
#
# The rotation is Q = H·D: block Hadamard H after D = diag(s), where s is
# a seeded ±1 vector over the hidden channels (randomized Hadamard, as in
# QuaRot / QuIP#), or D = I for the plain transform (seed=None).
#
#   producer:  W' = Q·W  = H·D·W   (output axis: rows × s, then H)
#   consumer:  W' = W·Qᵀ = W·D·H   (input axis: columns × s, then H)
#
# H and D are symmetric, so both are "multiply the residual axis by s,
# then apply H along it", and every Q a producer writes is undone by the
# Qᵀ of the next consumer - provided they all share the SAME s. A
# producer's bias lives on its output axis: b' = H·D·b.
# ---------------------------------------------------------------------------
def _hidden_size(model) -> int:
    emb = _embed_tokens(model)
    if emb is not None and getattr(emb, "weight", None) is not None:
        return int(emb.weight.shape[-1])
    return int(_attn_in_projs(next(iter(_layers(model))))[0].weight.shape[-1])


def _rotate_producer(linear, block_size: int, signs: torch.Tensor | None = None) -> None:
    block_hadamard_inplace(linear.weight.data, axis=0, block=block_size, signs=signs)
    if getattr(linear, "bias", None) is not None:
        block_hadamard_inplace(linear.bias.data.view(1, -1), axis=-1, block=block_size, signs=signs)


@torch.no_grad()
def apply_residual_rotation(model, block_size: int = 128, seed: int | None = None) -> None:
    """Rotate every residual-stream weight by Q = H·D (see above). `seed`
    picks the random signs of D; None means D = I (plain Hadamard)."""
    # Rotating a shared embedding/lm_head tensor from both sides cancels out.
    untie_lm_head(model)
    signs = None if seed is None else random_signs(_hidden_size(model), seed)

    def rotate_last_axis(w: torch.Tensor) -> None:
        block_hadamard_inplace(w, axis=-1, block=block_size, signs=signs)

    # Token embeddings: a producer, but stored [vocab, hidden], so the
    # residual axis is the last one (e' = Q·e for every row e).
    tok_embed = _embed_tokens(model)
    if tok_embed is not None:
        rotate_last_axis(tok_embed.weight.data)

    for layer in _layers(model):
        # Consumers — input axis (last dim of weight in PyTorch [out, in])
        for w in (*_attn_in_projs(layer), *_ffn_in_projs(layer)):
            rotate_last_axis(w.weight.data)
        # Producers — output axis (first dim of weight)
        _rotate_producer(_attn_o(layer), block_size, signs)
        _rotate_producer(_ffn_down(layer), block_size, signs)

    lm_head = _lm_head(model)  # a consumer
    if lm_head is not None:
        rotate_last_axis(lm_head.weight.data)


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------
@torch.no_grad()
def rotate_llama_model(
    model, block_size: int = 128, fuse_norms: bool = True, seed: int | None = None
):
    """Rotate `model` in place. Returns it for fluent chaining.

    `seed` selects the randomized Hadamard H·diag(s) with seeded random
    signs s; None uses the plain Walsh-Hadamard H. Both are exact. The
    default stays None: measured through llama.cpp's quantizers (README,
    "Measure on your model"), random signs moved quality by a few percent
    either way, with no consistent direction across models or quant types.

    Raises UnsupportedModelError (before touching any weights) for model
    layouts the rotation would silently break."""
    check_supported(model)
    if fuse_norms:
        fuse_norms_into_next(model)
    apply_residual_rotation(model, block_size=block_size, seed=seed)
    return model
