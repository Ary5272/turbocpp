# turboquant

Offline Hadamard-rotation preprocessor for llama.cpp quantization (Q4_0,
Q4_K_M, Q6_K, …), at zero inference cost. Whether it improves quality
depends on the model: on the small models measured so far it didn't —
see [Results](#results) — so measure before you ship a rotated model.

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
                                                  llama.cpp does; compare its
                                                  perplexity with un-rotated.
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
- `--seed N` — randomized Hadamard: flip each hidden channel's sign with a
  seeded random ±1 before the Hadamard (QuaRot / QuIP# style). Exact, and
  the same seed always gives the same model; `--seed none` (the default)
  is the plain Walsh-Hadamard. It made no consistent difference in the
  [Results](#results)
- `--kv-cache` — also rotate each attention head's V/O pair, for a
  quantized V cache (`--cache-type-v q8_0`) on a llama.cpp that doesn't
  rotate the cache itself; see [V cache](#v-cache)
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
  original logits after rotation, also after save + reload — with the
  plain and the randomized Hadamard (`--seed`), and with `--kv-cache`
- The V/O rotation preserves the attention output under grouped-query
  attention, and its per-head signs follow the query → KV head mapping
- Seeds are deterministic (golden values; same seed → byte-identical
  checkpoint) and every rotated tensor depends on the seed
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
Hadamard block per head (with `--seed`, a randomized one per KV head).
Attention is linear in V, so the output is unchanged, but the V cache
now holds rotated vectors that quantize with less error. Run the model
with `--flash-attn --cache-type-v q8_0` (turbocpp) or `-fa on
--cache-type-v q8_0` (llama.cpp tools).

**Only on a llama.cpp that doesn't rotate the cache itself.** Since
[ggml-org/llama.cpp#21038](https://github.com/ggml-org/llama.cpp/pull/21038)
(April 2026; in the Docker image turbocpp runs) llama.cpp Hadamard-rotates
a quantized K and V cache at runtime, on by default. That gives the same
V gain, and on top of `--kv-cache` the two Hadamards cancel, so V is
cached unrotated again. Either let llama.cpp do it (skip `--kv-cache`;
it also covers K) or set `LLAMA_ATTN_ROT_DISABLE=1`. KL divergence from
an f16 cache, with f16 weights and a q4_0 V cache (`-fa on -ctv q4_0`):

| model, V/O rotation | llama.cpp default (rotates the cache) | `LLAMA_ATTN_ROT_DISABLE=1` |
|---|---|---|
| SmolLM2-135M, no `--kv-cache` (50 chunks) | 0.00353 | 0.00540 |
| SmolLM2-135M, `--kv-cache` | 0.00542 | 0.00353 |
| SmolLM2-135M, `--kv-cache --seed 0 / 1 / 2` | — | 0.00353 / 0.00344 / 0.00356 |
| Qwen2.5-0.5B, no `--kv-cache` (50 chunks) | 0.00488 | 0.00739 |
| Qwen2.5-0.5B, `--kv-cache` | 0.00740 | 0.00471 |
| Qwen2.5-0.5B, `--kv-cache --seed 0 / 1` | — | 0.00469 / 0.00451 |

K stays as it is: llama.cpp caches K *after* RoPE, which doesn't commute
with a Hadamard transform, so an offline rotation of `W_q`/`W_k` would
change the attention scores. llama.cpp's online rotation handles K.

## Math reference

For rotation `H` (orthogonal: `Hᵀ H = I`) applied to the residual stream:

- producers' output axis post-mul `H`:  `tok_embed`, `W_o`, `W_down`
  (and their biases)
- consumers' input axis post-mul `Hᵀ`:  `W_q`, `W_k`, `W_v`, `W_gate`,
                                         `W_up`, `lm_head`

Since `H Hᵀ = I`, every `H` introduced by a producer is cancelled by the
`Hᵀ` of the next consumer. The fp32 forward pass is therefore identical
up to float rounding.

With `--seed N` the rotation is `Q = H D`, `D = diag(s)`, `s` = seeded
random ±1 per hidden channel (`turboquant.hadamard.random_signs`, numpy's
PCG64, stable across versions): producers become `H D W` (biases
`H D b`), consumers `W D Hᵀ`. The same `s` is used throughout the
residual stream, so `Q Qᵀ = I` still cancels exactly.

The rotation only matters when we then quantize the rotated weights —
because Hadamard rotation Gaussianizes per-block distributions (CLT on
sums of ±x), the per-block max-abs that drives Q4 quant step shrinks
substantially. The reported ~0.3-0.5 ppl improvement at Q4_K_M on
LLaMA-2-7B hasn't been reproduced here; see [Results](#results).

## Results

Measured through llama.cpp (`turbocpp rotate` → `convert` → `quantize` →
`perplexity --kl-divergence`, wikitext-2 test, ctx 512): KL divergence
from the f16 model, lower is better.

| model | quant | base | fold γ only | plain H | random H (mean of seeds) |
|---|---|---|---|---|---|
| SmolLM2-135M | Q4_0 | 0.2213 | 0.4118 | 0.4191 | 0.4124 |
|  | Q4_K_M | 0.0498 | 0.0652 | 0.0627 | 0.0657 |
| Qwen2.5-0.5B | Q4_0 | 0.1312 | 0.2276 | 0.1652 | 0.1704 |
|  | Q4_K_M | 0.0322 | 0.0478 | 0.0382 | 0.0358 |
| TinyLlama-1.1B | Q4_0 | 0.0429 | 0.0456 | 0.0800 | 0.0836 |
|  | Q4_K_M | 0.0336 | 0.0532 | 0.0377 | 0.0422 |
|  | Q3_K_M | 0.0836 | 0.1191 | 0.0994 | 0.1072 |
| Qwen2.5-1.5B | Q4_0 | 0.0978 | 0.1298 | 0.1314 | 0.1380 |
|  | Q4_K_M | 0.0557 | 0.0868 | 0.0672 | 0.0672 |
|  | Q3_K_M | 0.1831 | 0.2738 | 0.2528 | 0.2569 |

Rotation was exact (the rotated f16 models match the original to a KL
divergence of at most 3·10⁻⁶) but quantized worse than the unrotated
model for every model and quant type, and random signs (`--seed`) didn't
change that: against the plain Hadamard they moved the KL divergence by
−8% to +14% per seed, and only 12 of 38 seeded runs came out ahead. Two
things cost quality: folding RMSNorm `γ` into the weights, which the
rotation needs, and spreading the few "massive activation" channels the
original weights ignore across whole blocks. A full-width Hadamard
(TinyLlama, 2048) landed in the same range as the 128-wide one.
Perplexities, seed spreads and the analysis are in the main README's
[Measure on your model](../README.md#does-this-run-faster-than-stock-llamacpp)
note.

## Related work

- **QuaRot** (Ashkboos et al., 2024) — full per-layer rotation calibration
- **SpinQuant** (Liu et al., 2024) — learned rotations
- **GPTQ** / **AWQ** — calibration-based, complementary to rotation

TurboQuant is the simplest member of this family — a block-local
Walsh-Hadamard transform (plain by default; `--seed N` adds QuaRot's
random sign flips), no calibration required, runs in seconds on a
single CPU.
