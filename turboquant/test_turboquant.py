"""Self-checks. Run with: pytest turboquant/test_turboquant.py"""

import math

import pytest
import torch

from turboquant.hadamard import (
    block_hadamard_inplace,
    hadamard_matrix,
    is_orthogonal,
)


def test_hadamard_orthogonal():
    for n in (2, 4, 8, 16, 32, 64, 128, 256):
        assert is_orthogonal(hadamard_matrix(n))


def test_hadamard_involution():
    """H is its own inverse: H(H(x)) = x."""
    torch.manual_seed(0)
    H = hadamard_matrix(64)
    x = torch.randn(64)
    y = H @ (H @ x)
    assert torch.allclose(x, y, atol=1e-5)


def test_block_hadamard_dot_product_preserved():
    """The whole point: rotation preserves dot products of paired vectors.

        dot(x, w) == dot(H(x), H(w))
    so quantizing H(W) and rotating activations through the same H gives
    the same answer as quantizing W and not rotating — except quantization
    error is much lower because H(W)'s blocks are Gaussianized.
    """
    torch.manual_seed(7)
    n = 256
    x = torch.randn(n, dtype=torch.float64)
    w = torch.randn(n, dtype=torch.float64)
    pre = torch.dot(x, w)

    xx = x.clone()
    ww = w.clone()
    # block-Hadamard is a 1D op; route it through a 2D path
    block_hadamard_inplace(xx.view(1, n), axis=-1, block=128)
    block_hadamard_inplace(ww.view(1, n), axis=-1, block=128)
    post = torch.dot(xx, ww)
    assert math.isclose(pre.item(), post.item(), rel_tol=1e-10, abs_tol=1e-9)


def test_block_hadamard_reduces_max_abs():
    """Heavy-tailed → near-Gaussian: per-block max-abs should drop."""
    torch.manual_seed(11)
    n = 256
    # Heavy-tailed: occasional outliers + small bulk.
    w = 0.1 * torch.randn(n)
    w[3] = 5.0  # tail
    w[120] = 4.5  # tail

    pre_max = w.abs().reshape(-1, 32).max(dim=1).values

    block_hadamard_inplace(w.view(1, n), axis=-1, block=128)
    post_max = w.abs().reshape(-1, 32).max(dim=1).values

    # Average per-block max-abs should drop substantially.
    assert post_max.mean() < pre_max.mean(), (
        f"rotation didn't help: pre={pre_max.mean()}, post={post_max.mean()}"
    )


def _build_tiny_model_unit_norms():
    """Tiny LLaMA-shaped model with γ=1 everywhere — used for the
    pure-rotation invariance test where fuse_norms is a no-op."""

    class TinyAttn(torch.nn.Module):
        def __init__(self, d, dk):
            super().__init__()
            self.q_proj = torch.nn.Linear(d, dk, bias=False)
            self.k_proj = torch.nn.Linear(d, dk, bias=False)
            self.v_proj = torch.nn.Linear(d, dk, bias=False)
            self.o_proj = torch.nn.Linear(dk, d, bias=False)

    class TinyMLP(torch.nn.Module):
        def __init__(self, d, df):
            super().__init__()
            self.gate_proj = torch.nn.Linear(d, df, bias=False)
            self.up_proj = torch.nn.Linear(d, df, bias=False)
            self.down_proj = torch.nn.Linear(df, d, bias=False)

    class TinyLayer(torch.nn.Module):
        def __init__(self, d, dk, df):
            super().__init__()
            # γ-only norm placeholder; γ pre-set to 1 so fuse_norms is a no-op.
            self.input_layernorm = torch.nn.LayerNorm(d, elementwise_affine=True, bias=False)
            self.self_attn = TinyAttn(d, dk)
            self.post_attention_layernorm = torch.nn.LayerNorm(
                d, elementwise_affine=True, bias=False
            )
            self.mlp = TinyMLP(d, df)

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(32, 256)
            self.model.layers = torch.nn.ModuleList([TinyLayer(256, 256, 384)])
            self.model.norm = torch.nn.LayerNorm(256, elementwise_affine=True, bias=False)
            self.lm_head = torch.nn.Linear(256, 32, bias=False)

    torch.manual_seed(13)
    m = TinyModel().double()
    # γ = 1 everywhere → fuse_norms is a no-op → the test isolates rotation.
    for ln in [
        m.model.layers[0].input_layernorm,
        m.model.layers[0].post_attention_layernorm,
        m.model.norm,
    ]:
        ln.weight.data.fill_(1.0)
    return m


def test_rotation_preserves_embed_qproj_dot():
    """With γ=1, rotating tok_embed (out axis) and q_proj (in axis) cancels:
    (emb_row · H) · (q_row · H)ᵀ = emb_row · q_rowᵀ
    """
    from turboquant.turboquant import apply_residual_rotation

    m = _build_tiny_model_unit_norms()

    x = torch.randint(0, 32, (1, 5))
    pre = m.model.embed_tokens(x) @ m.model.layers[0].self_attn.q_proj.weight.t()
    apply_residual_rotation(m, block_size=128)
    post = m.model.embed_tokens(x) @ m.model.layers[0].self_attn.q_proj.weight.t()
    assert torch.allclose(pre, post, atol=1e-9), (
        f"rotation invariance broken: max diff {(pre - post).abs().max()}"
    )


def test_norm_fusion_preserves_attn_input_path():
    """fuse_norms_into_next must preserve the value of `q_proj(γ ⊙ x)`:
        before: y = q_proj(γ ⊙ x)
        after:  y = (q_proj · diag(γ))(x), with γ ← 1
    Both should give bit-identical fp64 results.
    """
    from turboquant.turboquant import fuse_norms_into_next

    torch.manual_seed(17)
    m = _build_tiny_model_unit_norms()
    # Now scramble γ so fusion has real work to do.
    for ln in [
        m.model.layers[0].input_layernorm,
        m.model.layers[0].post_attention_layernorm,
        m.model.norm,
    ]:
        ln.weight.data = 0.5 + torch.rand_like(ln.weight).double()

    x = torch.randn(1, 5, 256, dtype=torch.float64)
    g = m.model.layers[0].input_layernorm.weight.data
    W = m.model.layers[0].self_attn.q_proj.weight.data
    pre = (g * x) @ W.t()  # γ ⊙ x then linear

    fuse_norms_into_next(m)

    g2 = m.model.layers[0].input_layernorm.weight.data
    W2 = m.model.layers[0].self_attn.q_proj.weight.data
    post = (g2 * x) @ W2.t()  # γ should now be 1; linear absorbed γ
    assert torch.allclose(pre, post, atol=1e-12), (
        f"fuse_norms_into_next changed output: max diff {(pre - post).abs().max()}"
    )
    assert torch.allclose(g2, torch.ones_like(g2)), "γ wasn't reset to 1"


def test_bench_rotation_helps_quantization():
    """The marquee claim — rotation actually reduces Q4 MSE on heavy-tailed
    weights — has to hold or the whole story is wrong."""
    from turboquant.bench import heavy_tailed_weight, measure

    W = heavy_tailed_weight(n_rows=512, n_cols=2048, seed=3)
    base = measure(W, bits=4, rotated=False)
    rot = measure(W, bits=4, rotated=True)
    # Conservative threshold: rotation must improve MSE by at least 2× on
    # this synthetic. Real LLaMA weights typically see 3-5×.
    assert rot.mse < base.mse / 2.0, (
        f"rotation didn't help enough: base MSE={base.mse:.3e}, rot MSE={rot.mse:.3e}"
    )


def _toy_attention(h, Wv, Wo, probs, n_heads, n_kv, head_dim):
    """softmax(QKᵀ)·V·W_oᵀ with given attention probabilities, GQA-aware."""
    v = (h @ Wv.t()).view(h.shape[0], n_kv, head_dim)
    group = n_heads // n_kv
    heads = [probs[i] @ v[:, i // group, :] for i in range(n_heads)]
    return torch.cat(heads, dim=-1) @ Wo.t()


@pytest.mark.parametrize("n_kv", [4, 2, 1])  # MHA, GQA, MQA
def test_kv_rotation_preserves_attention_output(n_kv):
    """Rotating V's head space and W_o's input axis by the same per-head H
    leaves attention's output unchanged for any attention pattern."""
    from turboquant.kvcache import rotate_kv_for_cache_quant

    m = _build_tiny_model_unit_norms()
    attn = m.model.layers[0].self_attn
    n_heads, head_dim = 4, 64
    attn.head_dim = head_dim
    attn.v_proj = torch.nn.Linear(256, n_kv * head_dim, bias=False).double()
    torch.manual_seed(23)
    T = 8
    h = torch.randn(T, 256, dtype=torch.float64)
    probs = torch.softmax(torch.randn(n_heads, T, T, dtype=torch.float64), dim=-1)
    Wq0, Wk0 = attn.q_proj.weight.clone(), attn.k_proj.weight.clone()
    pre = _toy_attention(h, attn.v_proj.weight, attn.o_proj.weight, probs, n_heads, n_kv, head_dim)

    assert rotate_kv_for_cache_quant(m) == head_dim

    post = _toy_attention(h, attn.v_proj.weight, attn.o_proj.weight, probs, n_heads, n_kv, head_dim)
    assert torch.allclose(pre, post, atol=1e-10), f"max diff {(pre - post).abs().max()}"
    # K is cached after RoPE, which doesn't commute with H: Q/K stay as-is.
    assert torch.equal(attn.q_proj.weight, Wq0) and torch.equal(attn.k_proj.weight, Wk0)


def test_kv_rotation_rejects_block_straddling_heads():
    from turboquant.kvcache import rotate_kv_for_cache_quant

    m = _build_tiny_model_unit_norms()
    m.model.layers[0].self_attn.head_dim = 64
    with pytest.raises(ValueError, match="divides head_dim"):
        rotate_kv_for_cache_quant(m, block_size=128)


# ---------------------------------------------------------------------------
# End-to-end on real (tiny, random-weight) Hugging Face architectures
# ---------------------------------------------------------------------------
_TINY = dict(
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=64,
    max_position_embeddings=64,
)


def _tiny_hf(cfg_name, model_name, **overrides):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, cfg_name):
        pytest.skip(f"transformers {transformers.__version__} has no {cfg_name}")
    cfg = getattr(transformers, cfg_name)(**{**_TINY, **overrides})
    torch.manual_seed(0)
    m = getattr(transformers, model_name)(cfg).eval().double()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() == 1 and "norm" in name:
                p.copy_(0.5 + torch.rand_like(p))  # non-trivial γ for the fusion pass
            elif p.dim() == 1:
                p.normal_(0, 0.1)  # biases
    return m


def _logits(m, ids):
    with torch.no_grad():
        return m(input_ids=ids).logits


def _rel_err(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


# HF's RMSNorm computes in fp32 even for fp64 models, so "identical" means
# ~1e-7 here; a broken rotation is off by ~1e-1.
_TOL = 1e-5

ARCHS = [
    ("llama", "LlamaConfig", "LlamaForCausalLM", {}),
    ("llama-tied", "LlamaConfig", "LlamaForCausalLM", {"tie_word_embeddings": True}),
    (
        "llama-biases",
        "LlamaConfig",
        "LlamaForCausalLM",
        {"attention_bias": True, "mlp_bias": True},
    ),
    ("mistral", "MistralConfig", "MistralForCausalLM", {}),
    ("qwen2-tied", "Qwen2Config", "Qwen2ForCausalLM", {"tie_word_embeddings": True}),
    ("qwen3", "Qwen3Config", "Qwen3ForCausalLM", {"head_dim": 32}),
    ("phi3-fused", "Phi3Config", "Phi3ForCausalLM", {"pad_token_id": 0}),
]


@pytest.mark.parametrize("label,cfg_name,model_name,overrides", ARCHS, ids=[a[0] for a in ARCHS])
def test_rotation_preserves_logits(label, cfg_name, model_name, overrides):
    from turboquant.kvcache import rotate_kv_for_cache_quant
    from turboquant.turboquant import rotate_llama_model

    m = _tiny_hf(cfg_name, model_name, **overrides)
    ids = torch.randint(0, _TINY["vocab_size"], (2, 12), generator=torch.Generator().manual_seed(1))
    ref = _logits(m, ids)
    emb0 = m.get_input_embeddings().weight.clone()

    rotate_llama_model(m, block_size=64)
    assert _rel_err(_logits(m, ids), ref) < _TOL
    assert not torch.allclose(m.get_input_embeddings().weight, emb0), "embeddings not rotated"
    assert m.lm_head.weight is not m.get_input_embeddings().weight
    assert m.config.tie_word_embeddings is False

    rotate_kv_for_cache_quant(m)
    assert _rel_err(_logits(m, ids), ref) < _TOL


def test_rotated_tied_model_survives_save_and_reload(tmp_path):
    """Untying must stick through save_pretrained/from_pretrained, or the
    reloaded model silently re-ties lm_head to the rotated embedding."""
    transformers = pytest.importorskip("transformers")
    from turboquant.turboquant import rotate_llama_model

    m = _tiny_hf("LlamaConfig", "LlamaForCausalLM", tie_word_embeddings=True)
    ids = torch.randint(0, _TINY["vocab_size"], (1, 10), generator=torch.Generator().manual_seed(2))
    ref = _logits(m, ids)
    rotate_llama_model(m, block_size=64)
    m.save_pretrained(tmp_path)
    m2 = transformers.AutoModelForCausalLM.from_pretrained(tmp_path).eval().double()
    assert m2.lm_head.weight is not m2.get_input_embeddings().weight
    assert _rel_err(_logits(m2, ids), ref) < _TOL


UNSUPPORTED = [
    ("gemma", "GemmaConfig", "GemmaForCausalLM", {"head_dim": 32}, "Gemma"),
    ("gemma2", "Gemma2Config", "Gemma2ForCausalLM", {"head_dim": 32}, "Gemma"),
    ("olmo2", "Olmo2Config", "Olmo2ForCausalLM", {}, "post/sandwich norm"),
    (
        "mixtral",
        "MixtralConfig",
        "MixtralForCausalLM",
        {"num_local_experts": 2},
        "mixture-of-experts",
    ),
    ("cohere", "CohereConfig", "CohereForCausalLM", {}, "LayerNorm"),
]


@pytest.mark.parametrize(
    "label,cfg_name,model_name,overrides,reason", UNSUPPORTED, ids=[u[0] for u in UNSUPPORTED]
)
def test_unsupported_architectures_are_refused_untouched(
    label, cfg_name, model_name, overrides, reason
):
    from turboquant.turboquant import UnsupportedModelError, rotate_llama_model

    m = _tiny_hf(cfg_name, model_name, **overrides)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    with pytest.raises(UnsupportedModelError, match=reason):
        rotate_llama_model(m, block_size=64)
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())


def _save_tiny_checkpoint(path, cfg_name="LlamaConfig", model_name="LlamaForCausalLM", **overrides):
    """A tiny fp32 checkpoint + word-level tokenizer, loadable by Auto*."""
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    m = _tiny_hf(cfg_name, model_name, **overrides).float()
    m.save_pretrained(path)
    vocab = {"[UNK]": 0, **{f"w{i}": i for i in range(1, 32)}}
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    tok.save_pretrained(path)
    return m


def test_cli_rotate_end_to_end(tmp_path, capsys):
    transformers = pytest.importorskip("transformers")
    from turboquant.cli import main

    src, out = tmp_path / "src", tmp_path / "out"
    m = _save_tiny_checkpoint(src, tie_word_embeddings=True)
    ids = torch.randint(0, _TINY["vocab_size"], (1, 10), generator=torch.Generator().manual_seed(3))
    ref = _logits(m, ids)

    assert main(["rotate", str(src), str(out), "--block", "64", "--kv-cache"]) == 0
    assert "self-check passed" in capsys.readouterr().out
    rotated = transformers.AutoModelForCausalLM.from_pretrained(out).eval()
    assert rotated.config.tie_word_embeddings is False
    assert _rel_err(_logits(rotated, ids), ref) < 1e-4
    # Tokenizer files are copied verbatim, not re-saved: a re-save writes the
    # host transformers' format, which the converter's transformers may not
    # read (transformers 5's list-valued extra_special_tokens breaks 4.x).
    for name in ("tokenizer.json", "tokenizer_config.json"):
        assert (out / name).read_bytes() == (src / name).read_bytes()


def test_cli_rotate_refuses_unsupported_and_failed_selfcheck(tmp_path):
    pytest.importorskip("transformers")
    from turboquant.cli import main

    gemma = tmp_path / "gemma"
    _save_tiny_checkpoint(gemma, "GemmaConfig", "GemmaForCausalLM", head_dim=32)
    with pytest.raises(SystemExit, match="can't rotate this model"):
        main(["rotate", str(gemma), str(tmp_path / "o1"), "--block", "64"])

    # Skipping the norm fusion really does break the model; the self-check
    # must catch it and refuse to save.
    llama = tmp_path / "llama"
    _save_tiny_checkpoint(llama)
    with pytest.raises(SystemExit, match="differ from the original"):
        main(["rotate", str(llama), str(tmp_path / "o2"), "--block", "64", "--no-fuse"])
    assert not (tmp_path / "o2" / "config.json").exists()
