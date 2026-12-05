# Changelog

All notable changes per release. Work on `main` since the last tag
collects under "Unreleased"; the release commit moves those notes under
the new version. `scripts/gen_changelog.sh` adds a one-line entry, from
the tagged commit's subject, for any tag that has none.

## [Unreleased]

### Fixed

- The GHCR images the README and `docker-compose.yml` name,
  `ghcr.io/ary5272/turbocpp:cpu`, `:server` and `:turboquant`, are now
  published (they follow `main`). Only suffixed tags such as `latest-cpu`
  and `v1.1.0-cpu` existed, so `docker pull` and `docker compose up`
  failed.

## [v1.1.0] - 2026-12-05

### Fixed

- `pick-wheel` / `doctor` / the Dockerfile: wheel URLs now match the
  `AIencoder/llama-cpp-wheels` layout (every URL used to 404) and default
  to llama-cpp-python 0.3.36 (`py3-none` wheels). The CPU-tier ladder
  matches the published builds (AVX-512 VBMI/BF16/AMX, AVX-VNNI), and
  stdout carries only URLs, so `pip install $(turbocpp pick-wheel)` works.
- Docker passthrough (`convert`, `quantize`, `perplexity`, `llama-bench`,
  `llama <tool>`, `speculative`): tools run as the container entrypoint
  (the image's `tools.sh` silently exited 0 on them), host paths are
  mounted and rewritten automatically, leading options like
  `llama-bench -m x.gguf` parse, and `speculative` uses the renamed
  `--spec-draft-n-max`.
- `rotate`: tied embeddings are untied before rotating (they used to be
  silently corrupted), producer biases and Phi-3's fused projections are
  rotated, Gemma / post-norm / LayerNorm / MoE models are refused instead
  of written out broken, the logits are checked before saving, and the
  tokenizer files are copied verbatim (a transformers 5 re-save broke
  `convert` with the image's transformers 4.x).
- `turboquant.kvcache.rotate_kv_for_cache_quant()` rotates only V/O, one
  block per head: K is cached after RoPE, so the old K/Q rotation changed
  the attention scores, and 128-wide blocks mixed 64-dim heads.
- `serve` crashed unless `--threads` was given; `embed` crashed on models
  that return per-token embeddings (now mean-pooled); `generate --logprobs`
  crashed on numpy floats and streaming counted one token too many.
- `chat`: a model error (e.g. context overflow) no longer kills the REPL,
  history is written atomically and validated on resume, bare `/save` /
  `/load` and unknown `/commands` are reported instead of sent to the model.
- `rm-model` now frees the blobs behind huggingface_hub's snapshot symlinks.
- `config validate` reports TOML errors instead of a traceback; `download`
  failures print a short error.
- Python 3.10: `tomli` is now a declared dependency (with an older
  huggingface_hub every config-reading command crashed).
- `perplexity --kl-divergence-base FILE` (or its alias `--save-all-logits`)
  mounts the logits file into the container (it was passed through
  unmapped, so llama-perplexity couldn't write it).
- `llama-bench -o json` (or `--output json`) passes the output format
  through unchanged; it was rewritten into a host path
  (`-o /host/<cwd>/json`), which llama-bench rejected, and the current
  directory was mounted for nothing. Other format words are likewise left
  alone even when a file of that name exists: llama-bench's `-oe` /
  `--output-err`, `--output-format` (`imatrix`, `llama-batched-bench`),
  `--embd-output-format` and `--reasoning-format`.
- `rotate --kv-cache` now warns that a llama.cpp with online K/V rotation
  (ggml-org/llama.cpp#21038, on by default, e.g. turbocpp's Docker image)
  cancels it: set `LLAMA_ATTN_ROT_DISABLE=1`, or skip `--kv-cache` and let
  llama.cpp rotate the cache.

### Added

- `--cache-type-k` / `--cache-type-v` on `generate`, `chat`, `serve` and
  `embed`, plus the `--n-batch` / `--rope-freq-*` / `--flash-attn` flags
  the README already listed for all four (only `generate` had them).
- `rotate --kv-cache` (V/O rotation for a quantized V cache), `--no-verify`,
  `--tolerance`; `pick-wheel --platform`, `--version`, `--check`;
  `--dry-run` on the Docker passthrough commands.
- `rotate --seed N`: randomized Hadamard `H·diag(s)`, with `s` a seeded
  random ±1 per hidden channel (and per KV head with `--kv-cache`), as in
  QuaRot / QuIP#. Exact and reproducible for every seed; off by default
  (`--seed none`), since it made no consistent difference on the models
  measured (README: "Measure on your model").

## [v1.0.0] - 2026-05-11

production-stable release - mega README rewrite + classifier bump

## [v0.32.1] - 2026-05-07

Dockerfile huggingface_hub bound aligned with pyproject

## [v0.32.0] - 2026-05-07

doctor exit-code docs, README usage examples, chat --history

## [v0.31.0] - 2026-05-07

chat --history PATH override + image_present timeout

## [v0.30.1] - 2026-05-07

image_present timeout to prevent doctor/info hang on stuck docker daemon

## [v0.30.0] - 2026-05-07

chat /load shape validation, _build_grammar conflict warning, pick-wheel py/variant overrides

## [v0.29.0] - 2026-05-07

_build_grammar conflict warning + tests

## [v0.28.0] - 2026-05-07

pick-wheel --py / --variant overrides

## [v0.27.0] - 2026-05-07

chat readline up-arrow + ctrl-R search

## [v0.26.1] - 2026-05-07

re-release with format-clean main (v0.26.0 wheel was fine but main ci was red)

## [v0.26.0] - 2026-05-07

split torch/transformers into [rotate] extra (base install ~5MB)

## [v0.25.0] - 2026-05-07

info --field for scriptable scalar extraction

## [v0.24.0] - 2026-05-07

_stop_list helper, _human_size, list-models KB/MB/GB

## [v0.23.0] - 2026-05-07

model-not-found friendly errors in _open_llama + serve pre-flight check

## [v0.22.0] - 2026-05-07

rotate --overwrite guard against accidental clobber

## [v0.21.0] - 2026-05-07

doctor README example, build-arg fix, sha256 paste-tolerance, chat-history test

## [v0.20.0] - 2026-05-07

serve config defaults + sampling-test extension

## [v0.19.0] - 2026-05-07

--top-k / --min-p / --repeat-penalty for generate+chat (via _sampling_kwargs)

## [v0.18.0] - 2026-05-06

cache_dir/state_dir refactor + CPU-only -ngl warning + ci timeouts

## [v0.17.0] - 2026-05-06

chat /help+/tokens, /save+/load polish, serve startup URL, speculative -ngl, rotate help, doctor color toggle

## [v0.16.0] - 2026-05-06

download hf://, speculative pre-flight, CI per-job timeouts, Dockerfile libopenblas0 + sanity probe

## [v0.15.0] - 2026-05-06

TURBOCPP_LLAMA_IMAGE override + doctor color/no-color + embed/tokenize TTY guard + speculative HF-ref help + grammar errors + Dockerfile sanity + docs

## [v0.14.0] - 2026-05-06

bench --format json + chat /help + epilog tips + chat system mismatch warn + bench scripts modernized + CONTRIBUTING + docker-compose fix + defaults_for hardening

## [v0.13.0] - 2026-05-06

turbocpp config subcommand + torch in runtime probe + serve --api-key generate + better docker-missing UX + llama list

## [v0.12.0] - 2026-05-06

speculative HF refs, /help, doctor --no-network, generate --n-batch/--rope-*/--flash-attn, download combined ref

## [v0.11.4] - 2026-05-06

chore: regen CHANGELOG.md for v0.11.4

## [v0.11.3] - 2026-05-06

chore: regen CHANGELOG.md for v0.11.3

## [v0.11.2] - 2026-05-06

chore: regen CHANGELOG.md for v0.11.2

## [v0.11.1] - 2026-05-06

chore: regen CHANGELOG.md for v0.11.1

## [v0.11.0] - 2026-05-06

chore: regen CHANGELOG.md for v0.11.0

## [v0.10.1] - 2026-05-06

fix Windows cp1252 crash on `turbocpp --help`

## [v0.10.0] - 2026-05-06

runtime_probe, version+rm-model, --n-gpu-layers, JSONL, default Q4_K_M, badges, CHANGELOG

## [v0.9.0] - 2026-05-05

better generate/chat/embed/serve, list-models/templates, quickstart

## [v0.8.0] - 2026-05-04

embed/tokenize/download cmds, grammar+stop+seed, config.toml, arm64 detect

## [v0.7.0] - 2026-05-03

doctor, persistent chat, lazy imports, ruff+mypy CI, real tests

## [v0.6.1] - 2026-05-03

— Dockerfile uses PyPI defaults; add mirror_wheels.py

## [v0.6.0] - 2026-05-03

HF mirror swap + real subcommands + correct speculative

## [v0.5.0] - 2026-05-02

fix(workflows): use real action SHAs instead of made-up ones

## [v0.4.0] - 2026-05-02

speculative decoding, CPU-tier auto-pick, GPU wheel path, ggml patch

## [v0.3.1] - 2026-05-02

release.yml: detect PYPI_API_TOKEN via a step output (GH Actions parse error)

## [v0.3.0] - 2026-04-30

release workflow + GitHub Releases install path

