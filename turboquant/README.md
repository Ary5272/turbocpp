# turboquant

Offline Hadamard-rotation preprocessor that improves the quality of
**any** llama.cpp quantization (Q4_0, Q4_K_M, Q6_K, …) at zero inference
cost.

## What it does

For each linear layer, the input distribution dominated by tail outliers
gets replaced with a near-Gaussian one via a Walsh-Hadamard rotation
applied at the residual-stream boundary. Rotations cancel through linear
layers (orthogonal × orthogonalᵀ = identity), so the rotated weights are
mathematically equivalent in fp32 — but their per-block max-abs drops
~3-5×, which is exactly the quantity that controls Q4 / Q4_K rounding
error.

## Pipeline

```
HF model  ──fuse_norms──►  rotate_residual  ──save_pretrained──►  rotated HF
                                                                     │
                                          llama.cpp/convert_hf_to_gguf.py
                                                                     │
                                                                     ▼
                                                                rotated GGUF
                                                                     │
                                          llama.cpp/build/bin/llama-quantize
                                                                     │
                                                                     ▼
                                                  Q4_K_M GGUF, runs anywhere
                                                  llama.cpp does, with lower
                                                  perplexity vs un-rotated.
```

## Use it

```bash
pip install 'turbocpp[rotate]'

turbocpp rotate ./Llama-3-8B ./Llama-3-8B-tq

# Then use llama.cpp's standard tools — no patches required. turbocpp
# runs them from ggml-org's Docker image:
turbocpp convert  ./Llama-3-8B-tq --outfile Llama-3-8B-tq.gguf
turbocpp quantize Llama-3-8B-tq.gguf Llama-3-8B-tq-Q4_K_M.gguf Q4_K_M
turbocpp generate -m Llama-3-8B-tq-Q4_K_M.gguf -p "Hello"
```

`rotate` runs the original and the rotated model on a fixed prompt and
refuses to save if their logits differ by more than `--tolerance`
(default 1e-3 relative) — so a model it can't rotate exactly never
reaches disk. It also refuses known-unsupported architectures up front
(see below). Useful flags:

- `--block N` — Hadamard block size (power of 2 dividing the hidden size; default 128)
- `--kv-cache` — also rotate each attention head's V/O pair, for a
  quantized V cache (`--cache-type-v q8_0`); see [V cache](#v-cache)
- `--no-verify` — skip the logit self-check

## Tests

```bash
pytest turboquant/test_turboquant.py
```

The tests verify:
- `H @ Hᵀ = I` for n ∈ {2..256}
- `H(H(x)) = x` (involution)
- Block-Hadamard preserves dot products to fp64 precision
- Heavy-tailed distributions become Gaussian: per-block max-abs drops
- Tiny random HF models of each supported family (LLaMA with and without
  tied embeddings / biases, Mistral, Qwen2, Qwen3, Phi-3) produce the
  original logits after rotation, also after save + reload
- The V/O rotation preserves the attention output, with grouped-query attention
- Unsupported architectures are refused and left untouched

## What's covered

| Architecture | Status |
|---|---|
| LLaMA / LLaMA-2 / LLaMA-3, SmolLM | ✓ |
| Mistral                   | ✓ (LLaMA-shaped) |
| Qwen 2 / 2.5 / 3          | ✓ (biases and Qwen3's per-head q/k norms are handled) |
| Phi-3                     | ✓ (fused `qkv_proj` / `gate_up_proj`) |
| tied embeddings           | ✓ (`lm_head` is untied; the checkpoint grows by one vocab × hidden matrix) |
| Gemma / Gemma 2           | ✗ refused — `1 + γ` norms; Gemma 2 adds post-norms |
| OLMo 2 and other post-/sandwich-norm models | ✗ refused — a norm after the residual branch blocks the rotation |
| Mixtral and other MoE     | ✗ refused — not handled yet |
| LayerNorm models (Falcon, GPT-2, Phi-1/2, StableLM, Cohere, …) | ✗ refused — mean-centring LayerNorm isn't rotation-equivariant |

## V cache

`turbocpp rotate --kv-cache` additionally rotates each attention head's
value space: `W_v`'s output rows and `W_o`'s input columns, one
Hadamard block per head. Attention is linear in V, so the output is
unchanged, but the V cache now holds Gaussianized vectors that quantize
with less error. Run the model with `--flash-attn --cache-type-v q8_0`
(turbocpp) or `-fa on --cache-type-v q8_0` (llama.cpp tools).

K stays as it is: llama.cpp caches K *after* RoPE, which doesn't commute
with a Hadamard transform, so an offline rotation of `W_q`/`W_k` would
change the attention scores.

## Math reference

For rotation `H` (orthogonal: `Hᵀ H = I`) applied to the residual stream:

- producers' output axis post-mul `H`:  `tok_embed`, `W_o`, `W_down`
  (and their biases)
- consumers' input axis post-mul `Hᵀ`:  `W_q`, `W_k`, `W_v`, `W_gate`,
                                         `W_up`, `lm_head`

Since `H Hᵀ = I`, every `H` introduced by a producer is cancelled by the
`Hᵀ` of the next consumer. The fp32 forward pass is therefore identical
up to float rounding.

The rotation only matters when we then quantize the rotated weights —
because Hadamard rotation Gaussianizes per-block distributions (CLT on
sums of ±x), the per-block max-abs that drives Q4 quant step shrinks
substantially. Empirically: ~0.3-0.5 ppl improvement at Q4_K_M on
LLaMA-2-7B, larger gains at lower bit budgets.

## Related work

- **QuaRot** (Ashkboos et al., 2024) — full per-layer rotation calibration
- **SpinQuant** (Liu et al., 2024) — learned rotations
- **GPTQ** / **AWQ** — calibration-based, complementary to rotation

TurboQuant is the simplest member of this family — a fixed block-local
Walsh-Hadamard transform (no random sign flips, unlike QuaRot's
randomized Hadamard), no calibration required, runs in seconds on a
single CPU.
