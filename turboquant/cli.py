"""Unified `turbocpp` CLI.

Run `turbocpp --help` for the up-to-date subcommand list (it auto-renders
from the argparse setup in `main()` below; keeping a duplicate list here
just rots).

Architecture notes (orient yourself before editing):

* Every subcommand handler is `_cmd_<name>(args) -> int`. argparse
  registration lives in `main()` near the bottom of this file.
* All Llama() construction goes through `_open_llama(args, **overrides)`
  so `-ngl`, `--n-batch`, `--rope-*`, `--flash-attn`, and HF-ref
  resolution are wired up exactly once.
* `runtime_probe.collect_runtime_topology()` is the single source of
  truth shared by `info` (JSON dump) and `doctor` (human-readable
  checklist). Add new probes there, not in either command.
* Commands that need llama.cpp tools (convert / quantize / perplexity
  / imatrix / llama-cli / llama-bench / speculative) are forwarded
  through `llama_docker.run_tool()` into ggml-org's official image -
  we don't vendor llama.cpp as a submodule anymore.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# rotate (delegates to the existing Python module — no behavior change)
# ---------------------------------------------------------------------------
def _from_pretrained_kwargs(torch) -> dict:
    """fp32 load kwargs that work across transformers 4.40 … 5.x: `dtype`
    replaced `torch_dtype` in 4.56, and on 4.x `low_cpu_mem_usage` (which
    avoids a second full copy of the weights) needs accelerate."""
    import importlib.util
    import re

    import transformers

    ver = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
    kw: dict = {"dtype" if ver >= (4, 56) else "torch_dtype": torch.float32}
    if ver < (5, 0) and importlib.util.find_spec("accelerate") is not None:
        kw["low_cpu_mem_usage"] = True
    return kw


def _probe_logits(model, torch):
    """Logits for a fixed pseudo-random prompt - the rotation self-check."""
    n_vocab = model.get_input_embeddings().weight.shape[0]
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, n_vocab, (1, 16), generator=g)
    with torch.no_grad():
        return model(input_ids=ids).logits.float()


# Rotation doesn't touch the tokenizer, so `rotate` copies these from the
# source byte-for-byte instead of re-saving them through AutoTokenizer:
# a tokenizer_config.json written by transformers 5 doesn't load in the
# transformers 4.x that llama.cpp's convert_hf_to_gguf.py runs on.
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "chat_template.jinja",
    "chat_template.json",
)


def _source_tokenizer_files(model_ref: str) -> list[Path]:
    """The tokenizer files of a local model dir or hub repo, or [] if they
    can't be found (the caller then falls back to AutoTokenizer)."""
    root = Path(model_ref).expanduser()
    if not root.is_dir():
        try:
            from huggingface_hub import snapshot_download

            root = Path(snapshot_download(model_ref, allow_patterns=list(_TOKENIZER_FILES)))
        except Exception:
            return []
    found = [root / n for n in _TOKENIZER_FILES if (root / n).is_file()]
    # A tokenizer needs one of these; added_tokens.json etc. alone isn't one.
    core = {"tokenizer.json", "tokenizer.model", "vocab.json", "vocab.txt"}
    return found if any(f.name in core for f in found) else []


def _rotation_seed(value: str) -> int | None:
    """`--seed` value: a non-negative int, or 'none' for the plain Hadamard."""
    if value.strip().lower() == "none":
        return None
    try:
        seed = int(value)
    except ValueError:
        seed = -1
    if seed < 0:
        raise argparse.ArgumentTypeError(f"expected an integer >= 0 or 'none', got {value!r}")
    return seed


def _cmd_rotate(args) -> int:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        sys.exit("rotate needs:  pip install 'turbocpp[rotate]'")

    from .kvcache import rotate_kv_for_cache_quant
    from .turboquant import UnsupportedModelError, check_supported, rotate_llama_model

    # Refuse to overwrite an existing non-empty output dir without an
    # explicit --overwrite. Saves the user from clobbering their last
    # rotation, which is expensive (minutes for a 7B model).
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        sys.exit(
            f"refusing to write into non-empty {args.out_dir} (pass --overwrite "
            f"to allow, or pick a different out_dir)"
        )

    print(f"loading {args.model_dir} ...")
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, **_from_pretrained_kwargs(torch))
    model.eval()
    # Resolve the tokenizer before the (slow) rotation so a missing one
    # fails fast.
    tok_files = _source_tokenizer_files(args.model_dir)
    tok = None if tok_files else AutoTokenizer.from_pretrained(args.model_dir)
    try:
        check_supported(model)
    except UnsupportedModelError as e:
        sys.exit(f"error: can't rotate this model: {e}")

    ref = None if args.no_verify else _probe_logits(model, torch)
    signs = "plain Hadamard" if args.seed is None else f"random signs, seed {args.seed}"
    print(f"rotating with block_size={args.block}, {signs} (fuse_norms={not args.no_fuse}) ...")
    try:
        rotate_llama_model(
            model, block_size=args.block, fuse_norms=not args.no_fuse, seed=args.seed
        )
        if args.kv_cache:
            blk = rotate_kv_for_cache_quant(model, seed=args.seed)
            print(f"rotated V/O per attention head (block {blk}) for V-cache quantization")
    except ValueError as e:  # e.g. hidden size not divisible by --block
        sys.exit(f"error: {e}")

    if ref is not None:
        out = _probe_logits(model, torch)
        rel = ((out - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()
        if not rel <= args.tolerance:
            sys.exit(
                f"error: rotated model's logits differ from the original (max rel err "
                f"{rel:.2e} > {args.tolerance:g}); not saving. This architecture probably "
                "isn't rotation-safe - pass --no-verify to save anyway."
            )
        print(f"self-check passed: max relative logit error {rel:.1e}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"saving rotated model to {args.out_dir} ...")
    model.save_pretrained(args.out_dir)
    if tok is not None:
        tok.save_pretrained(args.out_dir)
    else:
        import shutil

        for f in tok_files:
            shutil.copyfile(f, args.out_dir / f.name)
    print(
        "done. next: convert + quantize:\n"
        f"  turbocpp convert  {args.out_dir} --outfile {args.out_dir.name}.gguf\n"
        f"  turbocpp quantize {args.out_dir.name}.gguf "
        f"{args.out_dir.name}-Q4_K_M.gguf Q4_K_M"
    )
    if args.kv_cache:
        print(
            "then run with a quantized V cache, e.g.:  -fa on --cache-type-v q8_0\n"
            "note: llama.cpp builds with online K/V rotation (ggml-org/llama.cpp#21038, on by\n"
            "default, e.g. turbocpp's Docker image) cancel --kv-cache: set\n"
            "LLAMA_ATTN_ROT_DISABLE=1 for them, or rotate without --kv-cache and let\n"
            "llama.cpp rotate the cache"
        )
    return 0


# ---------------------------------------------------------------------------
# bench
# ---------------------------------------------------------------------------
def _cmd_bench(args) -> int:
    from .bench import run_bench

    run_bench(seed=args.seed, fmt=getattr(args, "format", "text"))
    return 0


# ---------------------------------------------------------------------------
# generate / serve — both go through llama-cpp-python
# ---------------------------------------------------------------------------
def _import_llama_cpp():
    try:
        from llama_cpp import Llama  # noqa: F401

        return None
    except ImportError:
        # `pick-wheel` returns the right URL for this CPU + Python combo,
        # which is dramatically more useful than naming a fixed variant.
        try:
            from .cpu_features import best_wheel_url

            url = best_wheel_url()
        except Exception:
            url = "https://huggingface.co/datasets/AIencoder/llama-cpp-wheels"
        return (
            "llama-cpp-python isn't installed. either:\n"
            "  pip install 'turbocpp[runtime]'\n"
            "or, on a platform where source-build fails (e.g. HF Spaces),\n"
            "use the prebuilt wheel matched to this host:\n"
            f"  pip install {url}\n"
            "  (or run `turbocpp pick-wheel --all` for the full fallback ladder)"
        )


def _build_grammar(args):
    """Construct a llama_cpp.LlamaGrammar from --grammar (GBNF) or
    --json-schema. Returns None when neither is provided.

    Helpful errors when paths are wrong - llama-cpp-python's own messages
    here are cryptic ('failed to parse grammar at offset 0' for a missing
    file) and we'd rather tell the user 'we couldn't read your file'."""
    from pathlib import Path

    from llama_cpp import LlamaGrammar  # type: ignore

    has_grammar = bool(getattr(args, "grammar", None))
    has_schema = bool(getattr(args, "json_schema", None))
    if has_grammar and has_schema:
        print(
            "[turbocpp] warning: --grammar and --json-schema both set; using --grammar",
            file=sys.stderr,
        )
    if has_grammar:
        path = Path(args.grammar)
        if not path.is_file():
            raise SystemExit(f"--grammar: file not found: {path}")
        text = path.read_text(encoding="utf-8")
        return LlamaGrammar.from_string(text)
    if has_schema:
        import json as _json

        path = Path(args.json_schema)
        if not path.is_file():
            raise SystemExit(f"--json-schema: file not found: {path}")
        schema_text = path.read_text(encoding="utf-8")
        try:
            schema_obj = _json.loads(schema_text)
        except _json.JSONDecodeError as e:
            raise SystemExit(f"--json-schema: invalid JSON in {path}: {e}") from None
        return LlamaGrammar.from_json_schema(_json.dumps(schema_obj))
    return None


def _is_chat_history(obj) -> bool:
    """A chat history is a list of {role: str, content: str, ...} dicts."""
    return isinstance(obj, list) and all(
        isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)
        for m in obj
    )


def _write_text_atomic(path: Path, text: str) -> None:
    """Write via a temp file + rename, so a crash or ctrl-C mid-write can't
    leave a truncated file behind."""
    import os

    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _msgs_to_markdown(msgs: list[dict]) -> str:
    """Render a chat history as a Markdown transcript."""
    out: list[str] = ["# turbocpp chat transcript", ""]
    for m in msgs:
        role = m.get("role", "?")
        head = {"system": "## system", "user": "## user", "assistant": "## assistant"}.get(
            role, f"## {role}"
        )
        out += [head, "", m.get("content", ""), ""]
    return "\n".join(out)


def _open_llama(args, **overrides):
    """Construct a llama_cpp.Llama with shared kwargs from `args`. Override
    or extend with **overrides (e.g. embedding=True, logits_all=True).
    Resolves model aliases via config.resolve_model."""
    from llama_cpp import Llama  # type: ignore

    from .config import resolve_model

    model_path = resolve_model(args.model)
    # Pre-check existence so the user gets `error: model not found: <path>`
    # rather than llama_cpp's opaque `failed to load model from` error.
    # (We skip this check for non-path model names that resolve_model
    # might've passed through unchanged - those will error inside Llama().)
    from pathlib import Path

    p = Path(model_path)
    if not p.exists():
        raise SystemExit(
            f"error: model not found: {p}\n"
            f"  (tried: '{args.model}' -> '{model_path}')\n"
            f"  hint: `turbocpp list-models` shows aliases + cached GGUFs"
        )
    kwargs = dict(
        model_path=str(p),
        n_ctx=getattr(args, "ctx", 2048),
        n_threads=getattr(args, "threads", 0) or None,
        seed=getattr(args, "seed", 0) if getattr(args, "seed", 0) != 0 else -1,
        verbose=False,
    )
    # GPU offload: -ngl N. -1 means "all layers", 0 = CPU only (default).
    ngl = getattr(args, "n_gpu_layers", 0)
    if ngl:
        kwargs["n_gpu_layers"] = ngl
        # Warn early if the installed wheel is CPU-only - llama-cpp-python
        # silently ignores n_gpu_layers in that case, which is confusing.
        try:
            from llama_cpp import llama_supports_gpu_offload  # type: ignore

            if not bool(llama_supports_gpu_offload()):
                print(
                    "[turbocpp] warning: -ngl was set but the installed "
                    "llama-cpp-python wheel is CPU-only. Install a GPU wheel:\n"
                    "  `turbocpp pick-wheel --gpu cuda12 | xargs pip install`",
                    file=sys.stderr,
                )
        except ImportError:
            pass
    kwargs.update(_perf_kwargs(args))
    kwargs.update(overrides)
    return Llama(**kwargs)


# ggml_type ids (ggml.h - part of the ABI, so stable) of the KV cache types
# llama.cpp accepts for --cache-type-k / --cache-type-v.
_KV_CACHE_TYPES = {
    "f32": 0,
    "f16": 1,
    "bf16": 30,
    "q8_0": 8,
    "q4_0": 2,
    "q4_1": 3,
    "iq4_nl": 20,
    "q5_0": 6,
    "q5_1": 7,
}


def _add_perf_args(p: argparse.ArgumentParser) -> None:
    """Llama() tuning flags shared by generate / chat / embed / serve."""
    p.add_argument(
        "--n-batch", type=int, default=0, metavar="N", help="logical batch size (0 = default)"
    )
    p.add_argument(
        "--rope-freq-base",
        type=float,
        default=0.0,
        metavar="F",
        help="override RoPE base frequency (advanced; 0 = use model's metadata)",
    )
    p.add_argument(
        "--rope-freq-scale",
        type=float,
        default=0.0,
        metavar="F",
        help="RoPE frequency scale for context-length stretching",
    )
    p.add_argument(
        "--flash-attn",
        action="store_true",
        help="enable flash attention if the build supports it",
    )
    p.add_argument(
        "--cache-type-k",
        choices=_KV_CACHE_TYPES,
        metavar="TYPE",
        help="KV cache data type for K (default f16; " + ", ".join(_KV_CACHE_TYPES) + ")",
    )
    p.add_argument(
        "--cache-type-v",
        choices=_KV_CACHE_TYPES,
        metavar="TYPE",
        help="KV cache data type for V, e.g. q8_0 (implies --flash-attn). "
        "Pairs with models rotated by `turbocpp rotate --kv-cache` on a llama.cpp "
        "without online K/V rotation (ggml-org/llama.cpp#21038).",
    )


def _perf_kwargs(args) -> dict:
    """Llama() / ModelSettings kwargs for the _add_perf_args flags the user
    set (subcommands without those flags get none)."""
    out: dict = {}
    for flag in ("n_batch", "rope_freq_base", "rope_freq_scale"):
        if getattr(args, flag, 0):
            out[flag] = getattr(args, flag)
    if getattr(args, "flash_attn", False):
        out["flash_attn"] = True
    for flag, key in (("cache_type_k", "type_k"), ("cache_type_v", "type_v")):
        name = getattr(args, flag, None)
        if name:
            out[key] = _KV_CACHE_TYPES[name]
    if out.get("type_v") not in (None, 0, 1, 30) and not out.get("flash_attn"):
        # llama.cpp refuses a quantized V cache without flash attention.
        print(
            "[turbocpp] note: a quantized V cache needs flash attention; enabling --flash-attn",
            file=sys.stderr,
        )
        out["flash_attn"] = True
    return out


def _sampling_kwargs(args) -> dict:
    """Collect llama-cpp-python sampler kwargs from `args`. Only forwards
    a knob when its argparse value differs from the inactive default, so
    subcommands that don't expose a particular flag (or users who didn't
    pass it) don't accidentally suppress llama.cpp's own defaults."""
    out: dict = {}
    if getattr(args, "temperature", None) is not None:
        out["temperature"] = args.temperature
    if getattr(args, "top_p", None) is not None:
        out["top_p"] = args.top_p
    top_k = getattr(args, "top_k", 0)
    if top_k:
        out["top_k"] = top_k
    min_p = getattr(args, "min_p", 0.0)
    if min_p:
        out["min_p"] = min_p
    rp = getattr(args, "repeat_penalty", 0.0)
    if rp:
        out["repeat_penalty"] = rp
    return out


def _stop_list(args) -> list[str] | None:
    """Filter out empty stop strings (`--stop ""` is a no-op the user
    likely didn't intend) and return None when nothing's left."""
    raw = getattr(args, "stop", None) or []
    cleaned = [s for s in raw if s]
    return cleaned or None


def _resolve_prompt(args) -> str:
    """generate accepts --prompt, --prompt-file, or stdin. This picks
    whichever is provided (precedence: -p > -f > stdin)."""
    if getattr(args, "prompt", None):
        return args.prompt
    if getattr(args, "prompt_file", None):
        from pathlib import Path

        return Path(args.prompt_file).read_text(encoding="utf-8")
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("error: provide -p PROMPT, -f FILE, or pipe text on stdin")


def _cmd_generate(args) -> int:
    err = _import_llama_cpp()
    if err:
        print(err, file=sys.stderr)
        return 2
    import time

    prompt = _resolve_prompt(args)
    logits_all = bool(args.logprobs and args.logprobs > 0)
    llm = _open_llama(args, logits_all=logits_all)
    grammar = _build_grammar(args)
    t0 = time.time()
    n = 0
    sampler = _sampling_kwargs(args)
    if args.logprobs and args.logprobs > 0:
        # Non-streaming, since llama-cpp-python only returns logprobs in
        # the full completion response.
        out = llm(
            prompt,
            max_tokens=args.n_predict,
            **sampler,
            stop=_stop_list(args),
            grammar=grammar,
            logprobs=args.logprobs,
            echo=False,
        )
        text = out["choices"][0]["text"]
        lp = out["choices"][0].get("logprobs") or {}
        sys.stdout.write(text)
        sys.stdout.flush()
        n = out["usage"]["completion_tokens"]
        if lp.get("top_logprobs"):
            import json as _json

            sys.stderr.write("\n--- top_logprobs ---\n")
            # Logprobs come back as numpy float32, which json can't encode.
            sys.stderr.write(_json.dumps(lp["top_logprobs"], indent=2, default=float))
            sys.stderr.write("\n")
    else:
        # Stream tokens as they're generated — no buffering wait.
        import json as _json

        jsonl = getattr(args, "format", "text") == "jsonl"
        for chunk in llm(
            prompt,
            max_tokens=args.n_predict,
            **sampler,
            stop=_stop_list(args),
            grammar=grammar,
            echo=False,
            stream=True,
        ):
            piece = chunk["choices"][0]["text"]
            if jsonl:
                sys.stdout.write(
                    _json.dumps(
                        {
                            "token": piece,
                            "index": n,
                            "finish_reason": chunk["choices"][0].get("finish_reason"),
                        }
                    )
                    + "\n"
                )
            else:
                sys.stdout.write(piece)
            sys.stdout.flush()
            # The last chunk only carries finish_reason (empty text): it's
            # not a token.
            if piece:
                n += 1
    dt = time.time() - t0
    if not args.quiet:
        print(
            f"\n\n[{n} tokens in {dt:.2f}s -> {n / max(dt, 1e-3):.1f} tok/s]",
            file=sys.stderr,
        )
    else:
        sys.stdout.write("\n")
    return 0


def _cmd_chat(args) -> int:
    """Multi-turn chat REPL with persistent history.

    History lives at ~/.cache/turbocpp/chat-<sha1(model_path)>.json so
    the next `turbocpp chat -m same.gguf` resumes the same conversation.
    Type `/help` inside the REPL for the slash-command list."""
    err = _import_llama_cpp()
    if err:
        print(err, file=sys.stderr)
        return 2
    import hashlib
    import json
    import os
    from pathlib import Path

    from .config import resolve_model, state_dir

    args.model = resolve_model(args.model)

    if getattr(args, "history", None):
        history_file = Path(os.path.expanduser(args.history)).resolve()
        history_file.parent.mkdir(parents=True, exist_ok=True)
    else:
        state = state_dir()
        state.mkdir(parents=True, exist_ok=True)
        model_id = hashlib.sha1(str(Path(args.model).resolve()).encode()).hexdigest()[:12]
        history_file = state / f"chat-{model_id}.json"

    msgs: list[dict] = []
    if not args.no_resume and history_file.exists():
        try:
            loaded = json.loads(history_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = None
        if _is_chat_history(loaded):
            msgs = loaded
            print(f"(resumed {len(msgs)} messages from {history_file.name})", file=sys.stderr)
        else:
            print(
                f"(ignoring unreadable history in {history_file}; it'll be overwritten)",
                file=sys.stderr,
            )
    if not msgs and args.system:
        msgs.append({"role": "system", "content": args.system})
    elif msgs and args.system:
        # Resumed history may carry a stale system prompt; if the user
        # passed --system this run, surface the mismatch so they can /reset
        # or accept it as-is. Silently overriding would be worse.
        existing_sys = next((m["content"] for m in msgs if m.get("role") == "system"), None)
        if existing_sys is not None and existing_sys != args.system:
            print(
                "(note: resumed history has a different system prompt than "
                "--system; use /system <NEW> or /reset to update)",
                file=sys.stderr,
            )

    # Route through _open_llama so n_gpu_layers + future shared kwargs
    # (e.g. n_batch, rope_freq_*) only have to be wired up in one place.
    llm = _open_llama(args, chat_format=args.chat_format or None)
    grammar = _build_grammar(args)

    def save():
        try:
            _write_text_atomic(history_file, json.dumps(msgs, indent=2))
        except OSError as e:
            print(f"(history save failed: {e})", file=sys.stderr)

    # Wire readline (stdlib on POSIX, missing on Windows) so the user gets
    # up-arrow recall + ctrl-R search inside the REPL.
    try:
        import readline  # noqa: F401
    except ImportError:
        pass  # Windows; chat still works, just without line editing.

    print(
        f"turbocpp chat - type /help for commands, /quit to exit\nhistory: {history_file}",
        file=sys.stderr,
    )

    def _read_user() -> str | None:
        """Returns next user message, or None on EOF/quit. /multi reads
        until a line that's just `EOF` (heredoc-style)."""
        try:
            line = input("\n› ")
        except (EOFError, KeyboardInterrupt):
            return None
        if line.strip() == "/multi":
            print("  (multi-line: end with a single line saying EOF)", file=sys.stderr)
            buf: list[str] = []
            while True:
                try:
                    nxt = input("… ")
                except (EOFError, KeyboardInterrupt):
                    break
                if nxt.strip() == "EOF":
                    break
                buf.append(nxt)
            return "\n".join(buf)
        return line

    while True:
        user = _read_user()
        if user is None:
            print()
            save()
            return 0
        s = user.strip()
        if not s:
            continue
        if s in ("/help", "/?"):
            print(
                "  /quit, /exit          end the session (history saved)\n"
                "  /reset                clear conversation\n"
                "  /history              dump conversation so far\n"
                "  /tokens               report token count of current history\n"
                "  /system <TEXT>        replace the system prompt (no TEXT clears it)\n"
                "  /save <PATH>          save to PATH (.md or .json by extension)\n"
                "  /load <PATH>          load JSON conversation from PATH\n"
                "  /multi                next message reads until a line saying EOF",
                file=sys.stderr,
            )
            continue
        if s == "/tokens":
            # Cheap conservative estimate: count BPE tokens of every message's
            # content joined. Doesn't include chat-template framing tokens
            # but gets the user 90% of the way to a context-budget answer.
            try:
                joined = "\n".join(m.get("content", "") for m in msgs).encode("utf-8")
                ids = llm.tokenize(joined, add_bos=False)
                print(
                    f"({len(ids)} tokens of content; ctx={args.ctx})",
                    file=sys.stderr,
                )
            except Exception as e:
                print(f"(token count failed: {e})", file=sys.stderr)
            continue
        if s in ("/quit", "/exit"):
            save()
            return 0
        if s == "/reset":
            msgs = [{"role": "system", "content": args.system}] if args.system else []
            save()
            print("(history cleared)", file=sys.stderr)
            continue
        if s == "/history":
            for m in msgs:
                role = m["role"]
                content = m["content"]
                tag = {"system": "[sys]", "user": "[usr]", "assistant": "[ai ]"}.get(role, role)
                print(f"{tag} {content[:300]}{'…' if len(content) > 300 else ''}", file=sys.stderr)
            continue
        if s.startswith("/system ") or s == "/system":
            new_sys = s[len("/system ") :].strip() if s.startswith("/system ") else ""
            # Drop any existing system message; prepend the new one only if
            # non-empty (so `/system` alone clears the prompt).
            msgs = [m for m in msgs if m.get("role") != "system"]
            if new_sys:
                msgs.insert(0, {"role": "system", "content": new_sys})
                print("(system prompt updated)", file=sys.stderr)
            else:
                print("(system prompt cleared)", file=sys.stderr)
            save()
            continue
        cmd, _, arg = s.partition(" ")
        arg = arg.strip()
        if cmd in ("/save", "/load") and not arg:
            print(f"(usage: {cmd} PATH)", file=sys.stderr)
            continue
        if cmd == "/save":
            target = Path(os.path.expanduser(arg))
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.suffix.lower() == ".md":
                    target.write_text(_msgs_to_markdown(msgs), encoding="utf-8")
                else:
                    target.write_text(json.dumps(msgs, indent=2), encoding="utf-8")
                print(f"(saved to {target})", file=sys.stderr)
            except OSError as e:
                print(f"(save failed: {e})", file=sys.stderr)
            continue
        if cmd == "/load":
            target = Path(os.path.expanduser(arg))
            try:
                loaded = json.loads(target.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                print(f"(load failed: {e})", file=sys.stderr)
                continue
            if not _is_chat_history(loaded):
                print("(load failed: expected a list of {role, content} dicts)", file=sys.stderr)
                continue
            msgs = loaded
            save()
            print(f"(loaded {len(msgs)} messages from {target})", file=sys.stderr)
            continue
        if cmd[1:].isalpha() and cmd.startswith("/"):
            # `/word` is a command; a message that merely starts with a
            # path (`/etc/hosts is ...`) still goes to the model.
            print(f"(unknown command {cmd} - /help lists them)", file=sys.stderr)
            continue

        msgs.append({"role": "user", "content": user})
        reply = ""
        chat_sampler = _sampling_kwargs(args)
        import time as _time

        t0 = _time.time()
        n_chunks = 0
        try:
            for chunk in llm.create_chat_completion(
                messages=msgs,
                max_tokens=args.n_predict,
                **chat_sampler,
                stop=_stop_list(args),
                grammar=grammar,
                stream=True,
            ):
                delta = chunk["choices"][0]["delta"].get("content") or ""
                if delta:
                    sys.stdout.write(delta)
                    sys.stdout.flush()
                    reply += delta
                    n_chunks += 1
        except KeyboardInterrupt:
            print("\n(interrupted)", file=sys.stderr)
        except Exception as e:
            # e.g. the conversation outgrew --ctx, or the chat template
            # rejected the message order. Drop the failed turn and carry on.
            print(f"\n(error: {e})", file=sys.stderr)
            if "context" in str(e).lower():
                print(f"(/reset, or restart with a bigger --ctx than {args.ctx})", file=sys.stderr)
            if not reply:
                msgs.pop()
                continue
        if not reply:
            # Interrupted before any output: forget the turn rather than
            # keep a user message with no answer (templates that require
            # user/assistant alternation would reject the next request).
            msgs.pop()
            continue
        # Streaming chunks ≈ tokens for content; close enough for a UX hint.
        dt = _time.time() - t0
        if dt > 0.05:
            print(
                f"\n[~{n_chunks} chunks in {dt:.2f}s -> {n_chunks / max(dt, 1e-3):.1f} chunk/s]",
                file=sys.stderr,
            )
        msgs.append({"role": "assistant", "content": reply})
        save()


def _cmd_doctor(args) -> int:
    """Walk a checklist and print PASS / WARN / FAIL for each item.
    Exit code = number of FAILs. Shares its data source with `info` so
    they're always consistent."""
    import shutil
    import sys

    from .cpu_features import url_exists
    from .runtime_probe import collect_runtime_topology

    info = collect_runtime_topology()
    fails = 0
    # Suppress ANSI escapes when stdout isn't a TTY (e.g. piped to a file
    # or grep) - colored escapes confuse downstream parsers.
    use_color = sys.stdout.isatty() and not getattr(args, "no_color", False)

    def row(status, label, detail=""):
        nonlocal fails
        if status == "FAIL":
            fails += 1
        if use_color:
            col = {
                "PASS": "\033[32mPASS\033[0m",
                "WARN": "\033[33mWARN\033[0m",
                "FAIL": "\033[31mFAIL\033[0m",
            }.get(status, status)
        else:
            col = status
        print(f"  [{col}]  {label:<38} {detail}")

    print(f"turbocpp {info['turbocpp']} doctor — {sys.platform}")

    py = sys.version_info
    row(
        "PASS" if py >= (3, 10) else "FAIL",
        "python ≥ 3.10",
        f"{py.major}.{py.minor}.{py.micro}",
    )

    v = info["cpu_variant"]
    # Only Linux x86_64 has per-CPU-tier builds; `basic*` tiers without AVX2
    # mean an old CPU (or a VM hiding its flags) and noticeably slower math.
    slow_tier = v.startswith("basic") and "avx2" not in v and "avx512" not in v
    row("WARN" if slow_tier else "PASS", "cpu feature variant", v)

    lcpp = info["llama_cpp"]
    if lcpp.get("installed"):
        row("PASS", "llama-cpp-python", lcpp.get("version", "?"))
        gpu = lcpp.get("gpu_offload")
        row(
            "PASS" if gpu else "WARN",
            "llama-cpp-python GPU offload",
            "yes" if gpu else "CPU-only build" if gpu is False else "couldn't probe",
        )
    else:
        row(
            "WARN",
            "llama-cpp-python",
            "not installed — `pip install $(turbocpp pick-wheel)` (prebuilt wheel)",
        )

    if info["docker_present"]:
        row("PASS", "docker on PATH", shutil.which("docker") or "")
        row(
            "PASS" if info["llama_image_pulled"] else "WARN",
            f"image {info['llama_image']}",
            "cached locally"
            if info["llama_image_pulled"]
            else "not pulled yet (auto on first use)",
        )
    else:
        row(
            "WARN",
            "docker on PATH",
            "missing — `turbocpp llama …` / convert / quantize unavailable",
        )

    g = info["gpu"]
    row("PASS" if g else "WARN", "GPU", g or "none detected (CPU-only)")

    t = info["torch"]
    if t.get("installed"):
        bits = []
        if t.get("cuda_available"):
            bits.append("cuda")
        if t.get("mps_available"):
            bits.append("mps")
        row("PASS", "torch (rotate)", f"{t.get('version')} ({', '.join(bits) or 'cpu'})")
    else:
        row("WARN", "torch (rotate)", "not installed - `pip install torch transformers`")

    # HF wheel mirror reachability — kept in doctor only since it costs network.
    if getattr(args, "no_network", False):
        row("WARN", "HF wheel URL reachable", "skipped (--no-network)")
    else:
        url = info["best_wheel_url"]
        ok = url_exists(url, timeout=5) if url else False
        if not url:
            row("WARN", "HF wheel URL reachable", "no prebuilt wheel for this platform")
        elif ok:
            row("PASS", "HF wheel URL reachable", url.rsplit("/", 1)[-1])
        elif ok is False:
            row("WARN", "HF wheel URL reachable", f"404: {url}")
        else:
            row("WARN", "HF wheel URL reachable", "couldn't reach huggingface.co")

    print(f"\n{'OK' if fails == 0 else f'{fails} failure(s)'}.", file=sys.stderr)
    return fails


def _cmd_info(args) -> int:
    """Print the runtime topology as JSON. Single source of truth lives
    in runtime_probe.collect_runtime_topology() so info and doctor agree.

    With --field KEY, prints just the value at that top-level key (or
    a `dotted.path` walking nested dicts) - lets shell scripts skip jq."""
    import json

    from .runtime_probe import collect_runtime_topology

    info = collect_runtime_topology()
    field = getattr(args, "field", None)
    if field:
        node: object = info
        for part in field.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                print(f"error: no such field: {field}", file=sys.stderr)
                return 2
        if isinstance(node, (dict, list)):
            print(json.dumps(node, indent=2))
        else:
            # Scalar: print bare so shells can `var=$(turbocpp info --field ...)`.
            print(node)
        return 0
    print(json.dumps(info, indent=2))
    return 0


def _cmd_version(args) -> int:
    """Print just the version (matches `turbocpp --version`)."""
    from . import __version__

    print(__version__)
    return 0


def _cmd_rm_model(args) -> int:
    """Delete cached GGUFs in ~/.cache/turbocpp/models/. With --all wipes
    the whole cache; otherwise pass exact filename(s)."""
    from .config import cache_dir

    cache = cache_dir()
    if not cache.is_dir():
        print("(no cache directory)", file=sys.stderr)
        return 0

    if args.all:
        files = list(cache.rglob("*.gguf"))
    else:
        if not args.names:
            print("error: pass filenames to delete or --all", file=sys.stderr)
            return 2
        files = []
        for n in args.names:
            files += list(cache.rglob(n))
        if not files:
            print(f"no match for {args.names}", file=sys.stderr)
            return 1

    # Dedupe while preserving order (rglob with identical patterns can
    # return the same path twice when a name matches multiple subtrees).
    files = list(dict.fromkeys(files))

    if args.dry_run:
        for p in files:
            print(p)
        return 0
    freed = 0
    # `turbocpp download` (without --flat) stores files in huggingface_hub's
    # layout: snapshots/<rev>/x.gguf is a symlink to blobs/<sha>. Removing
    # just the symlink frees nothing, so collect the blobs and delete the
    # ones no remaining snapshot links to.
    cache_root = cache.resolve()
    blobs: set[Path] = set()
    for p in files:
        try:
            if p.is_symlink():
                target = p.resolve()
                if target.is_relative_to(cache_root):
                    blobs.add(target)
            else:
                freed += p.stat().st_size
            p.unlink()
            print(f"rm {p}", file=sys.stderr)
        except OSError as e:
            print(f"failed to delete {p}: {e}", file=sys.stderr)
    if blobs:
        still_linked = {q.resolve() for q in cache.rglob("*") if q.is_symlink()}
        for b in blobs - still_linked:
            try:
                sz = b.stat().st_size
                b.unlink()
                freed += sz
            except OSError as e:
                print(f"failed to delete {b}: {e}", file=sys.stderr)
    print(f"freed {freed / 1e9:.2f} GB", file=sys.stderr)
    return 0


def _cmd_speculative(args) -> int:
    """Speculative decoding via llama.cpp's own `llama-speculative` binary
    (delegated through the official Docker image). The previous in-process
    Python harness mutated `Llama.n_tokens` to roll back the KV cache —
    that's not a public API, breaks across llama-cpp-python versions, and
    silently produced wrong results when it didn't crash. This path uses
    the upstream-tested implementation."""
    from pathlib import Path

    from .config import resolve_model
    from .llama_docker import docker_available, render_docker_cmd, run_tool

    # HF refs (`owner/repo:file.gguf` or `hf://...`) are downloaded to the
    # cache; run_tool bind-mounts each model's directory into the container.
    target_p = Path(resolve_model(args.model)).resolve()
    draft_p = Path(resolve_model(args.draft)).resolve()
    for label, p in (("target (-m)", target_p), ("draft (-d)", draft_p)):
        if not p.is_file():
            print(f"error: {label} not found: {p}", file=sys.stderr)
            return 2

    forwarded = [
        "-m",
        str(target_p),
        "-md",
        str(draft_p),
        "-p",
        args.prompt,
        "-n",
        str(args.n_predict),
        "--spec-draft-n-max",  # renamed from --draft-max upstream
        str(args.lookahead),
        "-c",
        str(args.ctx),
    ]
    if args.threads:
        forwarded += ["-t", str(args.threads)]
    if getattr(args, "n_gpu_layers", 0):
        # same offload for the draft, or it silently stays on the CPU
        forwarded += ["-ngl", str(args.n_gpu_layers), "-ngld", str(args.n_gpu_layers)]
    if getattr(args, "dry_run", False):
        print(render_docker_cmd("llama-speculative", forwarded, image=args.image))
        return 0
    if not docker_available():
        print(
            "error: speculative decoding delegates to llama-speculative "
            "in ggml-org/llama.cpp:full. Install Docker first.",
            file=sys.stderr,
        )
        return 2
    return run_tool("llama-speculative", forwarded, image=args.image)


def _cmd_embed(args) -> int:
    """Compute sentence embeddings via llama-cpp-python's `Llama(embedding=True)`.
    Reads each input line as a separate sentence, prints `tab`-joined floats."""
    err = _import_llama_cpp()
    if err:
        print(err, file=sys.stderr)
        return 2
    import json

    # Source-of-text precedence: --text > --input > piped stdin. The old
    # code went stdin-first which made `embed --text 'hi'` block on a TTY.
    if args.text:
        sentences = [args.text]
    elif args.input and args.input != "-":
        from pathlib import Path

        sentences = [
            line.rstrip("\n")
            for line in Path(args.input).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif not sys.stdin.isatty():
        sentences = [line.rstrip("\n") for line in sys.stdin if line.strip()]
    else:
        sentences = []
    if not sentences:
        print("nothing to embed (use --text TEXT, -i FILE, or pipe text on stdin)", file=sys.stderr)
        return 2

    llm = _open_llama(args, embedding=True)

    def _l2_normalize(v):
        s = sum(x * x for x in v) ** 0.5
        return [x / s for x in v] if s > 0 else v

    out = []
    pooled_note = False
    for s in sentences:
        v = llm.create_embedding(s)["data"][0]["embedding"]
        if v and isinstance(v[0], list):
            # Models without a pooling type in their GGUF (plain LLMs, as
            # opposed to embedding models) return one vector per token.
            # Mean-pool them into one sentence vector.
            if not pooled_note:
                print(
                    "[turbocpp] note: model returns per-token embeddings; mean-pooling them",
                    file=sys.stderr,
                )
                pooled_note = True
            v = [sum(col) / len(v) for col in zip(*v, strict=True)]
        if args.normalize:
            v = _l2_normalize(v)
        out.append({"text": s, "embedding": v})

    if args.format == "tsv":
        for row in out:
            sys.stdout.write("\t".join(f"{x:.6g}" for x in row["embedding"]) + "\n")
    elif args.format == "jsonl":
        for row in out:
            sys.stdout.write(json.dumps(row) + "\n")
    else:  # json
        sys.stdout.write(json.dumps(out, indent=2))
        sys.stdout.write("\n")
    return 0


def _cmd_tokenize(args) -> int:
    """Tokenize a prompt and report ids + count. Useful for context-budget
    estimation before a long generation."""
    err = _import_llama_cpp()
    if err:
        print(err, file=sys.stderr)
        return 2

    if args.text:
        text = args.text
    elif args.input and args.input != "-":
        from pathlib import Path

        text = Path(args.input).read_text(encoding="utf-8")
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        print(
            "tokenize needs input: --text TEXT, -i FILE, or piped stdin",
            file=sys.stderr,
        )
        return 2

    llm = _open_llama(args)
    ids = llm.tokenize(text.encode("utf-8"), add_bos=args.add_bos)
    if args.format == "ids":
        print(" ".join(str(i) for i in ids))
    elif args.format == "pieces":
        for i in ids:
            piece = llm.detokenize([i]).decode("utf-8", errors="replace")
            print(f"{i}\t{piece!r}")
    else:  # count
        print(len(ids))
    return 0


def _cmd_download(args) -> int:
    """Fetch a GGUF (or any single file) from a HuggingFace repo to
    ~/.cache/turbocpp/models/. Wraps huggingface_hub with progress + a
    sha256 integrity check on completion."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("needs: pip install huggingface_hub", file=sys.stderr)
        return 2
    from .config import cache_dir

    cache = cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    # Allow `turbocpp download owner/repo:file.gguf` (HF-ref form) as a
    # shorthand for `turbocpp download owner/repo file.gguf`. Lets users
    # paste the same identifier they'd use with `-m`.
    repo, filename = args.repo, args.filename
    if repo.startswith("hf://"):
        # `hf://owner/repo/path/file.gguf` form (no FILENAME positional).
        rest = repo[len("hf://") :]
        parts = rest.split("/", 2)
        if len(parts) >= 3:
            repo, filename = f"{parts[0]}/{parts[1]}", parts[2]
    elif filename is None and ":" in repo and repo.count("/") == 1:
        repo, _, filename = repo.partition(":")
    if filename is None:
        print(
            "error: pass FILENAME, use owner/repo:file.gguf, or hf://owner/repo/file.gguf",
            file=sys.stderr,
        )
        return 2
    try:
        path = hf_hub_download(
            repo_id=repo,
            filename=filename,
            cache_dir=str(cache),
            local_dir=str(cache) if args.flat else None,
        )
    except Exception as e:  # missing repo/file, auth, network, ...
        msg = str(e).strip().splitlines()[0] if str(e).strip() else ""
        print(f"error: couldn't download {repo}/{filename}: {type(e).__name__}", file=sys.stderr)
        if msg:
            print(f"  {msg}", file=sys.stderr)
        return 1
    print(path)
    if args.sha256:
        import hashlib

        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        actual = h.hexdigest()
        # Tolerate `sha256:abc...` prefix, surrounding whitespace, and
        # mixed case - common copy/paste sources include all three.
        expected = args.sha256.strip().lower().removeprefix("sha256:")
        if actual != expected:
            print(f"sha256 mismatch: expected {expected}, got {actual}", file=sys.stderr)
            return 3
        print(f"sha256 ok ({actual})", file=sys.stderr)
    return 0


def _cmd_list_models(args) -> int:
    """List GGUFs available to turbocpp: aliases from config.toml + files
    in ~/.cache/turbocpp/models/."""
    from .config import cache_dir, load

    cfg = load()
    aliases = cfg.get("models", {}) or {}
    cache = cache_dir()
    cache_files = sorted(cache.rglob("*.gguf")) if cache.is_dir() else []

    if args.format == "json":
        import json

        print(
            json.dumps(
                {
                    "aliases": aliases,
                    "cache": [
                        {"path": str(p), "size_bytes": p.stat().st_size} for p in cache_files
                    ],
                },
                indent=2,
            )
        )
    else:
        if aliases:
            print("# aliases (from ~/.config/turbocpp/config.toml)")
            for k, v in aliases.items():
                print(f"  {k:<20}  {v}")
        else:
            print("# (no aliases configured - see config.py docstring)")
        print()
        if cache_files:
            print(f"# cached GGUFs in {cache}:")
            total = 0
            for p in cache_files:
                size = p.stat().st_size
                total += size
                print(f"  {_human_size(size):>9}  {p}")
            print(f"# total: {len(cache_files)} files, {_human_size(total)}")
        else:
            print(f"# (no GGUFs in {cache} - fetch one with `turbocpp download REPO FILE`)")
    return 0


def _human_size(n_bytes: int) -> str:
    """Format byte count as KB/MB/GB to one decimal."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n_bytes >= scale:
            return f"{n_bytes / scale:.1f} {unit}"
    return f"{n_bytes} B"


def _cmd_list_templates(args) -> int:
    """Print the chat templates llama-cpp-python knows about."""
    err = _import_llama_cpp()
    if err:
        print(err, file=sys.stderr)
        return 2
    from llama_cpp import llama_chat_format

    registry = getattr(llama_chat_format, "LlamaChatCompletionHandlerRegistry", None)
    handlers = getattr(registry, "_chat_handlers", None) if registry is not None else None
    formats = sorted(handlers.keys()) if handlers else []
    # llama-cpp-python's API for this varies; fall back to attribute probe.
    if not formats:
        formats = sorted(
            n
            for n in dir(llama_chat_format)
            if not n.startswith("_")
            and callable(getattr(llama_chat_format, n))
            and n not in {"register_chat_format", "register_chat_completion_handler"}
        )
    for n in formats:
        print(n)
    return 0


def _cmd_config(args) -> int:
    """`turbocpp config show|init|path` - inspect / scaffold the toml file."""
    from .config import config_path, load

    p = config_path()
    op = args.op
    if op == "path":
        print(p)
        return 0
    if op == "show":
        if not p.is_file():
            print(f"# (no config at {p})")
            return 0
        print(p.read_text(encoding="utf-8"), end="")
        return 0
    if op == "init":
        if p.is_file() and not args.force:
            print(f"refusing to overwrite {p} (pass --force)", file=sys.stderr)
            return 2
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            "# turbocpp config - all sections optional. Re-generate any time\n"
            "# with `turbocpp config init --force`.\n\n"
            "[defaults]\n"
            "# threads = 8        # CPU threads (0 = auto)\n"
            "# ctx     = 4096     # default context window\n\n"
            "[defaults.generate]\n"
            "# temperature = 0.7\n"
            "# top_p       = 0.95\n\n"
            "[defaults.chat]\n"
            '# system    = "You are a concise assistant."\n'
            "# n_predict = 1024\n\n"
            "[models]\n"
            "# Aliases: turbocpp generate -m tiny -p 'hi'\n"
            '# tiny  = "~/models/tinyllama-Q4_K_M.gguf"\n',
            encoding="utf-8",
        )
        print(f"wrote {p}")
        return 0
    # `validate` - parse and exit non-zero if the file is malformed.
    if op == "validate":
        if not p.is_file():
            print(f"# (no config at {p})")
            return 0
        cfg = load()
        if not cfg:
            # load() swallows parse errors and returns {}; re-parse to surface them
            try:
                import tomllib  # py>=3.11
            except ImportError:
                import tomli as tomllib  # type: ignore[no-redef]
            try:
                with p.open("rb") as f:
                    tomllib.load(f)
            except (OSError, tomllib.TOMLDecodeError) as e:
                print(f"error: {p}: {e}", file=sys.stderr)
                return 1
        print("ok")
        return 0
    raise SystemExit(f"unknown op: {op}")


def _cmd_quickstart(args) -> int:
    """Download a tiny known-good GGUF and run a one-shot generation, so
    a fresh `pip install turbocpp[runtime]` can prove it works."""
    err = _import_llama_cpp()
    if err:
        print(err, file=sys.stderr)
        return 2
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("needs: pip install huggingface_hub", file=sys.stderr)
        return 2
    from .config import cache_dir

    cache = cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    repo = "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF"
    fname = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
    print(f"[1/2] downloading {fname} from {repo} ...", file=sys.stderr)
    path = hf_hub_download(repo_id=repo, filename=fname, cache_dir=str(cache))
    print(f"   → {path}", file=sys.stderr)

    print("[2/2] generating sample completion ...", file=sys.stderr)
    from llama_cpp import Llama

    llm = Llama(model_path=path, n_ctx=512, verbose=False)
    out = llm(
        "Q: What is the capital of France?\nA:",
        max_tokens=24,
        temperature=0.0,
        echo=False,
        stop=["\n"],
        stream=False,
    )
    # stream=False guarantees a Mapping rather than an iterator.
    assert isinstance(out, dict), f"expected dict, got {type(out)}"
    text = out["choices"][0]["text"].strip()
    print(f"\nmodel said: {text}\n")
    print("✓ turbocpp + llama-cpp-python work on this host.")
    return 0


def _cmd_llama_passthrough(args) -> int:
    """Forward to a binary in ggml-org's official llama.cpp image. Host
    paths in the arguments are bind-mounted and rewritten (see llama_docker)."""
    from .llama_docker import LLAMA_TOOLS, build_docker_cmd, docker_available, run_tool

    tool = getattr(args, "_tool", None) or args.tool
    if tool == "--list" or tool == "list":
        for t in LLAMA_TOOLS:
            print(t)
        return 0
    if tool not in LLAMA_TOOLS:
        print(
            f"unknown tool {tool!r}; choose from {', '.join(LLAMA_TOOLS)}",
            file=sys.stderr,
        )
        return 2

    rest = list(args.rest or [])
    if rest and rest[0] == "--":
        rest = rest[1:]
    # Default Q4_K_M when `turbocpp quantize IN OUT` is called with only
    # the two GGUF paths (the third positional is normally the quant type).
    if tool == "llama-quantize" and len(rest) == 2 and not any(r.startswith("-") for r in rest):
        rest.append("Q4_K_M")
        print("[turbocpp] no quant type given, defaulting to Q4_K_M", file=sys.stderr)

    mounts = {}
    for spec in args.mount:
        # Split from the right: the host side may contain ':' (C:\models:/models),
        # and docker's trailing options (:ro, :z) ride along with the target.
        host, sep, ctr = spec.rpartition(":")
        if sep and ctr and not ctr.startswith("/") and ":" in host:
            host, _, target = host.rpartition(":")
            ctr = f"{target}:{ctr}"
        if not sep or not host or not ctr.startswith("/"):
            print(f"bad --mount {spec!r}; expected host_dir:/container/dir[:ro]", file=sys.stderr)
            return 2
        mounts[host] = ctr

    ports = {}
    for spec in args.port:
        if ":" not in spec:
            print(f"bad --port {spec!r}; expected host:container", file=sys.stderr)
            return 2
        h, c = spec.split(":", 1)
        try:
            ports[int(h)] = int(c)
        except ValueError:
            print(f"bad --port {spec!r}; both sides must be integers", file=sys.stderr)
            return 2

    kwargs = dict(image=args.image, mounts=mounts, ports=ports, interactive=sys.stdin.isatty())
    try:
        cmd = build_docker_cmd(tool, rest, **kwargs)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if getattr(args, "dry_run", False):
        import shlex

        print(" ".join(shlex.quote(c) for c in cmd))
        return 0
    if not docker_available():
        print(
            f"error: `turbocpp {tool}` needs Docker (we delegate to "
            f"ggml-org/llama.cpp:full). Install Docker Desktop or the "
            f"`docker` CLI, then re-run.",
            file=sys.stderr,
        )
        return 2
    return run_tool(tool, rest, **kwargs)


def _cmd_pick_wheel(args) -> int:
    """Print wheel URL(s) on stdout - and nothing else there, so
    `pip install $(turbocpp pick-wheel)` works. Notes go to stderr."""
    from .cpu_features import (
        CPU_TIER_NAMES,
        LLAMA_CPP_VERSION,
        NoWheelError,
        candidate_urls,
        detect_variant,
        host_platform,
        url_exists,
    )

    def note(msg: str) -> None:
        print(f"# {msg}", file=sys.stderr)

    version = args.version or LLAMA_CPP_VERSION
    plat = args.platform or host_platform()
    py_override = args.py.replace(".", "") if args.py else None  # "3.11" -> "311"
    if args.variant and plat != "linux-x86_64":
        print(
            f"error: --variant only applies to linux-x86_64 wheels; {plat} has a single build",
            file=sys.stderr,
        )
        return 2
    try:
        urls = candidate_urls(
            variant=args.variant, py_version=py_override, version=version, plat=plat, gpu=args.gpu
        )
    except NoWheelError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not args.all:
        urls = urls[:1]

    if args.gpu:
        note(f"gpu backend: {args.gpu} ({plat}, llama-cpp-python {version})")
    elif args.variant:
        note(f"variant: {args.variant} ({plat}, llama-cpp-python {version})")
        if args.variant.startswith("basic") and args.variant not in CPU_TIER_NAMES:
            note(
                f"{args.variant} isn't a CPU tier pick-wheel knows, so that wheel may not "
                f"exist (--check verifies). Known tiers: {', '.join(CPU_TIER_NAMES)}"
            )
    elif args.platform and args.platform != host_platform():
        note(f"{plat} wheel; host CPU not probed for a foreign --platform")
    else:
        note(f"variant: {detect_variant()} ({plat}, llama-cpp-python {version})")
    if py_override and urls and "py3-none" in urls[0]:
        note(f"--py ignored: {version} wheels are py3-none (any CPython 3)")

    rc = 0
    for i, u in enumerate(urls):
        if args.check:
            ok = url_exists(u)
            if ok is False:
                note(f"missing (404): {u}")
                rc = rc or (1 if i == 0 else 0)
                continue
            if ok is None:
                note(f"could not verify (network?): {u}")
                rc = rc or (1 if i == 0 else 0)
        print(u)
    return rc


def _cmd_serve(args) -> int:
    err = _import_llama_cpp()
    if err:
        print(err, file=sys.stderr)
        return 2
    # llama-cpp-python ships its own OpenAI-compatible FastAPI server.
    # We just dispatch into it with the right CLI args.
    try:
        import uvicorn
        from llama_cpp.server.app import create_app
        from llama_cpp.server.settings import ModelSettings, ServerSettings
    except ImportError:
        print(
            "serve needs llama-cpp-python's server extras:\n"
            "  pip install 'llama-cpp-python[server]'",
            file=sys.stderr,
        )
        return 2

    # Resolve API key from --api-key, $TURBOCPP_API_KEY, or none.
    # Special-case: --api-key generate (or env=generate) emits a fresh
    # 32-char URL-safe random key, so users can spin up an authed server
    # without first inventing a secret.
    import os as _os
    import secrets

    from .config import resolve_model

    api_key = args.api_key or _os.environ.get("TURBOCPP_API_KEY", "")
    if api_key.lower() in ("generate", "auto", "random"):
        api_key = secrets.token_urlsafe(24)
        print(f"[serve] generated API key: {api_key}", file=sys.stderr)

    ssettings_kwargs: dict = dict(host=args.host, port=args.port)
    if api_key:
        ssettings_kwargs["api_key"] = api_key
    server_settings = ServerSettings(**ssettings_kwargs)

    model_path = resolve_model(args.model)
    from pathlib import Path

    if not Path(model_path).exists():
        print(
            f"error: model not found: {model_path}\n"
            f"  (tried: '{args.model}' -> '{model_path}')\n"
            f"  hint: `turbocpp list-models` shows aliases + cached GGUFs",
            file=sys.stderr,
        )
        return 2
    ms_kwargs: dict = dict(model=model_path, n_ctx=args.ctx)
    # ModelSettings requires n_threads >= 1; leave it out for its own
    # default (half the cores) unless --threads was given.
    if args.threads > 0:
        ms_kwargs["n_threads"] = args.threads
    # GPU offload: --n-gpu-layers / -ngl
    ngl = getattr(args, "n_gpu_layers", 0)
    if ngl:
        ms_kwargs["n_gpu_layers"] = ngl
    ms_kwargs.update(_perf_kwargs(args))
    model_settings = [ModelSettings(**ms_kwargs)]
    app = create_app(
        server_settings=server_settings,
        model_settings=model_settings,
    )
    if not args.quiet:
        print(
            f"[serve] http://{args.host}:{args.port}  (OpenAI-compatible: "
            f"/v1/chat/completions, /v1/completions, /v1/embeddings)",
            file=sys.stderr,
        )
        if api_key:
            print(
                f"[serve] auth required: 'Authorization: Bearer {api_key[:6]}...' (truncated)",
                file=sys.stderr,
            )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _defaults_for(subcommand: str) -> dict:
    """Pull subcommand defaults from ~/.config/turbocpp/config.toml. Empty
    on missing file or parse error."""
    try:
        from .config import defaults_for

        return defaults_for(subcommand)
    except Exception:
        return {}


def _ensure_utf8_stdio() -> None:
    """Force stdout/stderr to UTF-8 on Windows. Default `cp1252` blows up on
    non-ASCII chars in argparse help (e.g. the em-dash in our description),
    crashing `turbocpp --help` before the user sees anything. PEP 540
    `PYTHONUTF8=1` would fix it too, but most users won't set it."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, OSError):
            pass


# `turbocpp <alias> ...` -> llama.cpp tool in the official image.
_LLAMA_ALIASES = {
    "convert": ("convert_hf_to_gguf.py", "HF model -> GGUF (delegates to llama.cpp image)"),
    "quantize": ("llama-quantize", "GGUF -> quantized GGUF"),
    "perplexity": ("llama-perplexity", "compute perplexity on a corpus"),
    "imatrix": ("llama-imatrix", "build an importance matrix for K-quants"),
    "llama-cli": ("llama-cli", "raw llama-cli passthrough"),
    "llama-bench": ("llama-bench", "official llama.cpp microbench"),
}


def _split_alias_argv(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Split `turbocpp <alias> [turbocpp opts] [--] tool args...`.

    argparse can't do this itself: a REMAINDER positional that comes first
    refuses to start with an option, so `turbocpp llama-bench -m x.gguf`
    died with "unrecognized arguments: -m". We peel off the leading
    turbocpp options and hand the rest to the tool verbatim."""
    valued = {"--image", "--mount", "--port"}
    flags = {"--dry-run", "-h", "--help"}
    head: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "--":
            i += 1
            break
        if t.split("=", 1)[0] in valued:
            n = 1 if "=" in t else 2
            head += tokens[i : i + n]
            i += n
        elif t in flags:
            head.append(t)
            i += 1
        else:
            break
    return head, tokens[i:]


def main(argv=None) -> int:
    _ensure_utf8_stdio()
    from . import __version__

    p = argparse.ArgumentParser(
        prog="turbocpp",
        description="llama.cpp + TurboQuant - unified CLI",
        epilog=(
            "Tips:\n"
            "  -m accepts: local GGUF | config alias | hf://owner/repo/file.gguf\n"
            "             | owner/repo:file.gguf  (auto-fetched from HF Hub)\n"
            "  Run `turbocpp doctor` for an environment health check.\n"
            "  Run `turbocpp config init` to scaffold ~/.config/turbocpp/config.toml.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-V", "--version", action="version", version=f"turbocpp {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    # rotate
    pr = sub.add_parser(
        "rotate",
        help="apply Hadamard rotation to a HF model (offline TurboQuant prep)",
    )
    pr.add_argument(
        "model_dir",
        type=Path,
        help="HF model directory (or repo id - transformers will auto-download)",
    )
    pr.add_argument("out_dir", type=Path, help="output directory")
    pr.add_argument("--block", type=int, default=128, help="Hadamard block size (power of 2)")
    pr.add_argument(
        "--seed",
        type=_rotation_seed,
        default=None,
        metavar="N|none",
        help="flip the hidden channels' signs with seeded random +-1 before each Hadamard "
        "(randomized Hadamard H*diag(s), as in QuaRot); 'none' = plain Walsh-Hadamard "
        "(default: none). Every seed is exact; the same seed gives the same output",
    )
    pr.add_argument(
        "--no-fuse", action="store_true", help="skip RMSNorm gamma -> linear fusion (debug)"
    )
    pr.add_argument(
        "--overwrite",
        action="store_true",
        help="allow writing into a non-empty out_dir (default: refuse to clobber)",
    )
    pr.add_argument(
        "--kv-cache",
        action="store_true",
        help="also rotate each head's V/O pair so a quantized V cache "
        "(llama.cpp: -fa on --cache-type-v q8_0) loses less precision. Only for a "
        "llama.cpp that doesn't rotate the cache itself: builds with "
        "ggml-org/llama.cpp#21038 (e.g. turbocpp's Docker image) do, on by default, "
        "and cancel this rotation unless run with LLAMA_ATTN_ROT_DISABLE=1",
    )
    pr.add_argument(
        "--no-verify",
        action="store_true",
        help="skip the before/after logits self-check (saves two forward passes)",
    )
    pr.add_argument(
        "--tolerance",
        type=float,
        default=1e-3,
        help="max relative logit error the self-check accepts (default: 1e-3)",
    )
    pr.set_defaults(func=_cmd_rotate)

    # bench
    pb = sub.add_parser("bench", help="synthetic rotation/quant MSE microbench")
    pb.add_argument("--seed", type=int, default=0)
    pb.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="output format (json is machine-readable; text is the default report)",
    )
    pb.set_defaults(func=_cmd_bench)

    # generate
    gd = _defaults_for("generate")
    pg = sub.add_parser("generate", help="run inference via llama-cpp-python")
    pg.add_argument(
        "-m",
        "--model",
        required=True,
        help="GGUF path | alias | hf://owner/repo/file.gguf | owner/repo:file.gguf",
    )
    pg.add_argument(
        "-p", "--prompt", default=None, help="prompt text (else --prompt-file or stdin)"
    )
    pg.add_argument("-f", "--prompt-file", default=None, help="read prompt from this file")
    pg.add_argument("-n", "--n-predict", type=int, default=gd.get("n_predict", 128))
    pg.add_argument("-t", "--temperature", type=float, default=gd.get("temperature", 0.7))
    pg.add_argument("--top-p", type=float, default=gd.get("top_p", 0.95))
    pg.add_argument(
        "--top-k", type=int, default=gd.get("top_k", 0), help="0 = disabled (uses model default)"
    )
    pg.add_argument(
        "--min-p", type=float, default=gd.get("min_p", 0.0), help="min-p sampling threshold"
    )
    pg.add_argument(
        "--repeat-penalty",
        type=float,
        default=gd.get("repeat_penalty", 0.0),
        help="penalize repeating tokens (>1.0 = stronger; 0.0 = disabled)",
    )
    pg.add_argument("--ctx", type=int, default=gd.get("ctx", 2048))
    pg.add_argument("--threads", type=int, default=gd.get("threads", 0))
    pg.add_argument(
        "--seed", type=int, default=gd.get("seed", 0), help="RNG seed (0 = random per call)"
    )
    pg.add_argument(
        "--stop", action="append", default=[], help="stop sequence; repeat for multiple"
    )
    pg.add_argument("--grammar", help="path to a GBNF grammar file")
    pg.add_argument("--json-schema", help="path to a JSON schema (constrains output)")
    pg.add_argument(
        "--logprobs",
        type=int,
        default=0,
        metavar="N",
        help="report top-N logprobs per token (disables streaming)",
    )
    pg.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="suppress timing stats; just print the completion text",
    )
    pg.add_argument(
        "-ngl",
        "--n-gpu-layers",
        type=int,
        default=0,
        metavar="N",
        help="offload N transformer layers to GPU (-1 = all). Requires a "
        "GPU-built llama-cpp-python wheel.",
    )
    pg.add_argument(
        "--format",
        choices=("text", "jsonl"),
        default="text",
        help="output format: 'text' streams raw tokens, 'jsonl' emits one "
        "JSON line per token (good for piping into jq).",
    )
    _add_perf_args(pg)
    pg.set_defaults(func=_cmd_generate)

    # serve
    sd = _defaults_for("serve")
    ps = sub.add_parser("serve", help="OpenAI-compatible HTTP server")
    ps.add_argument(
        "-m",
        "--model",
        required=True,
        help="GGUF path | alias | hf://owner/repo/file.gguf | owner/repo:file.gguf",
    )
    ps.add_argument("--host", default=sd.get("host", "127.0.0.1"))
    ps.add_argument("--port", type=int, default=sd.get("port", 8080))
    ps.add_argument("--ctx", type=int, default=sd.get("ctx", 4096))
    ps.add_argument("--threads", type=int, default=sd.get("threads", 0))
    ps.add_argument(
        "--api-key",
        default="",
        help="require Bearer auth on every request (also reads "
        "TURBOCPP_API_KEY env var). Empty string = no auth. "
        "Pass 'generate' (or 'auto' / 'random') to mint a fresh "
        "32-char URL-safe key on startup.",
    )
    ps.add_argument("-q", "--quiet", action="store_true", help="suppress startup banner")
    ps.add_argument(
        "-ngl",
        "--n-gpu-layers",
        type=int,
        default=0,
        metavar="N",
        help="offload N transformer layers to GPU (-1 = all). Requires a "
        "GPU-built llama-cpp-python wheel.",
    )
    _add_perf_args(ps)
    ps.set_defaults(func=_cmd_serve)

    # speculative
    psp = sub.add_parser(
        "speculative", help="speculative decoding: small draft + big target (1.5-3x faster)"
    )
    psp.add_argument(
        "-m",
        "--model",
        required=True,
        help="target GGUF | alias | hf://owner/repo/file.gguf | owner/repo:file.gguf",
    )
    psp.add_argument(
        "-d",
        "--draft",
        required=True,
        help="draft GGUF | alias | hf://owner/repo/file.gguf | owner/repo:file.gguf",
    )
    psp.add_argument("-p", "--prompt", required=True)
    psp.add_argument("-n", "--n-predict", type=int, default=128)
    psp.add_argument(
        "-k", "--lookahead", type=int, default=4, help="number of draft tokens proposed per round"
    )
    psp.add_argument("--ctx", type=int, default=2048)
    psp.add_argument("--threads", type=int, default=0)
    psp.add_argument(
        "-ngl",
        "--n-gpu-layers",
        type=int,
        default=0,
        metavar="N",
        help="forwarded as `-ngl N` to llama-speculative (needs a GPU image, e.g. --image :full-cuda)",
    )
    psp.add_argument("--image", default=None, help="override llama.cpp image tag (e.g. :full-cuda)")
    psp.add_argument(
        "--dry-run", action="store_true", help="print the docker command instead of running it"
    )
    psp.set_defaults(func=_cmd_speculative)

    # chat (multi-turn REPL with auto chat template + persistent history)
    cd = _defaults_for("chat")
    pc = sub.add_parser("chat", help="multi-turn chat REPL (auto template, persistent history)")
    pc.add_argument(
        "-m",
        "--model",
        required=True,
        help="GGUF path | alias | hf://owner/repo/file.gguf | owner/repo:file.gguf",
    )
    pc.add_argument("-s", "--system", default=cd.get("system", ""), help="system prompt")
    pc.add_argument("-n", "--n-predict", type=int, default=cd.get("n_predict", 512))
    pc.add_argument("-t", "--temperature", type=float, default=cd.get("temperature", 0.7))
    pc.add_argument("--top-p", type=float, default=cd.get("top_p", 0.95))
    pc.add_argument("--top-k", type=int, default=cd.get("top_k", 0))
    pc.add_argument("--min-p", type=float, default=cd.get("min_p", 0.0))
    pc.add_argument("--repeat-penalty", type=float, default=cd.get("repeat_penalty", 0.0))
    pc.add_argument("--ctx", type=int, default=cd.get("ctx", 4096))
    pc.add_argument("--threads", type=int, default=cd.get("threads", 0))
    pc.add_argument("--seed", type=int, default=cd.get("seed", 0))
    pc.add_argument(
        "--stop", action="append", default=[], help="stop sequence; repeat for multiple"
    )
    pc.add_argument("--grammar", help="path to a GBNF grammar file")
    pc.add_argument("--json-schema", help="path to a JSON schema (constrains output)")
    pc.add_argument(
        "--chat-format",
        default="",
        help="force template (llama-3, chatml, mistral-instruct, "
        "…); blank = auto from GGUF metadata",
    )
    pc.add_argument(
        "--no-resume",
        action="store_true",
        help="don't load previous conversation from ~/.cache/turbocpp/chat-*.json",
    )
    pc.add_argument(
        "--history",
        metavar="PATH",
        help="explicit history JSON path (default: ~/.cache/turbocpp/chat-<sha>.json)",
    )
    pc.add_argument(
        "-ngl",
        "--n-gpu-layers",
        type=int,
        default=0,
        metavar="N",
        help="offload N transformer layers to GPU (-1 = all)",
    )
    _add_perf_args(pc)
    pc.set_defaults(func=_cmd_chat)

    # embed
    pe = sub.add_parser("embed", help="compute sentence embeddings")
    pe.add_argument(
        "-m",
        "--model",
        required=True,
        help="GGUF path | alias | hf://owner/repo/file.gguf | owner/repo:file.gguf",
    )
    pe.add_argument("--text", help="single sentence (else reads stdin/--input lines)")
    pe.add_argument("-i", "--input", help="path to a text file (one sentence per line)")
    pe.add_argument("--format", choices=("json", "jsonl", "tsv"), default="json")
    pe.add_argument(
        "--normalize",
        action="store_true",
        help="L2-normalize each vector (cosine-similarity-ready)",
    )
    pe.add_argument("--ctx", type=int, default=512)
    pe.add_argument("--threads", type=int, default=0)
    pe.add_argument(
        "-ngl",
        "--n-gpu-layers",
        type=int,
        default=0,
        metavar="N",
        help="offload N transformer layers to GPU",
    )
    _add_perf_args(pe)
    pe.set_defaults(func=_cmd_embed)

    # tokenize
    pt = sub.add_parser("tokenize", help="tokenize a prompt (count / ids / pieces)")
    pt.add_argument(
        "-m",
        "--model",
        required=True,
        help="GGUF path | alias | hf://owner/repo/file.gguf | owner/repo:file.gguf",
    )
    pt.add_argument("--text", help="text to tokenize")
    pt.add_argument("-i", "--input", help="file with text to tokenize")
    pt.add_argument("--format", choices=("count", "ids", "pieces"), default="count")
    pt.add_argument("--add-bos", action="store_true", help="prepend BOS token")
    pt.add_argument("--ctx", type=int, default=512)
    pt.add_argument("--threads", type=int, default=0)
    pt.set_defaults(func=_cmd_tokenize)

    # download
    pdl = sub.add_parser("download", help="fetch a GGUF (or any file) from HF")
    pdl.add_argument(
        "repo",
        help="HF repo id (e.g. TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF), or "
        "the combined `owner/repo:file.gguf` form",
    )
    pdl.add_argument("filename", nargs="?", help="exact filename inside the repo")
    pdl.add_argument("--sha256", help="if set, verify the downloaded file matches")
    pdl.add_argument(
        "--flat",
        action="store_true",
        help="dump straight into ~/.cache/turbocpp/models/ instead of HF's snapshot tree",
    )
    pdl.set_defaults(func=_cmd_download)

    # doctor (one-shot environment check)
    pd = sub.add_parser(
        "doctor",
        help="check turbocpp install health (deps, wheels, docker, GPU, ...)",
        description="Walk a checklist and print PASS / WARN / FAIL per item. "
        "Exit code = number of FAILs (suitable for shell scripts).",
    )
    pd.add_argument(
        "--no-network",
        action="store_true",
        help="skip the HF wheel-URL HEAD probe (offline / air-gapped)",
    )
    pd.add_argument("--no-color", action="store_true", help="disable ANSI color in PASS/WARN/FAIL")
    pd.set_defaults(func=_cmd_doctor)

    # info
    pi = sub.add_parser("info", help="show runtime topology (wheel, backends, GPU, ...)")
    pi.add_argument(
        "--field",
        help="dotted path to extract one value (e.g. 'cpu_variant', 'llama_cpp.version')",
    )
    pi.set_defaults(func=_cmd_info)

    # version
    pv = sub.add_parser("version", help="print just the package version")
    pv.set_defaults(func=_cmd_version)

    # rm-model
    prm = sub.add_parser(
        "rm-model",
        help="delete cached GGUFs in ~/.cache/turbocpp/models/",
    )
    prm.add_argument("names", nargs="*", help="exact filenames to delete (glob ok)")
    prm.add_argument("--all", action="store_true", help="wipe every cached GGUF")
    prm.add_argument(
        "--dry-run", action="store_true", help="print paths that would be deleted, don't delete"
    )
    prm.set_defaults(func=_cmd_rm_model)

    # list-models
    plm = sub.add_parser("list-models", help="list configured aliases + cached GGUFs")
    plm.add_argument("--format", choices=("text", "json"), default="text")
    plm.set_defaults(func=_cmd_list_models)

    # list-templates
    plt = sub.add_parser("list-templates", help="list chat templates known to llama-cpp-python")
    plt.set_defaults(func=_cmd_list_templates)

    # config (show / init / path / validate)
    pcfg = sub.add_parser("config", help="show / init / path / validate the turbocpp config.toml")
    pcfg.add_argument("op", choices=("show", "init", "path", "validate"))
    pcfg.add_argument("--force", action="store_true", help="(init) overwrite an existing file")
    pcfg.set_defaults(func=_cmd_config)

    # quickstart — zero-config "is this thing on?"
    pq = sub.add_parser("quickstart", help="download TinyLlama + run a sample completion")
    pq.set_defaults(func=_cmd_quickstart)

    # llama-cpp tool passthroughs (delegate to the official llama.cpp image)
    psp_tools = sub.add_parser(
        "llama",
        help="passthrough to a llama.cpp binary inside ggml-org's official "
        "Docker image (replaces the old git submodule)",
    )
    psp_tools.add_argument(
        "tool",
        help="binary name: llama-cli | llama-server | llama-quantize | "
        "llama-perplexity | llama-imatrix | llama-bench | llama-tokenize | "
        "llama-embedding | llama-gguf-split | llama-batched-bench | "
        "llama-speculative | llama-completion | convert_hf_to_gguf.py",
    )
    psp_tools.add_argument(
        "rest",
        nargs=argparse.REMAINDER,
        help="arguments forwarded to the tool (use -- to separate flags)",
    )
    psp_tools.add_argument(
        "--image",
        default=None,
        help="override image tag (default: ggml-org/llama.cpp:full; use :full-cuda for GPU)",
    )
    psp_tools.add_argument(
        "--mount", action="append", default=[], help="host:container bind mount, repeatable"
    )
    psp_tools.add_argument(
        "--port", action="append", default=[], help="host:container port forward, repeatable"
    )
    psp_tools.add_argument(
        "--dry-run", action="store_true", help="print the docker command instead of running it"
    )
    psp_tools.set_defaults(func=_cmd_llama_passthrough)

    # convenience aliases for the most-used tools
    for alias, (tool, h) in _LLAMA_ALIASES.items():
        ap = sub.add_parser(
            alias,
            help=h,
            description=f"{h}. Options for turbocpp go BEFORE the tool's own arguments; "
            "host paths in those arguments are mounted into the container automatically.",
        )
        ap.add_argument("rest", nargs=argparse.REMAINDER, help=f"arguments for {tool}")
        ap.add_argument("--image", default=None, help="image or tag, e.g. :full-cuda")
        ap.add_argument(
            "--mount", action="append", default=[], help="extra host_dir:/container/dir mount"
        )
        ap.add_argument("--port", action="append", default=[], help="host:container port")
        ap.add_argument(
            "--dry-run", action="store_true", help="print the docker command instead of running it"
        )
        ap.set_defaults(func=_cmd_llama_passthrough, _tool=tool)

    # pick-wheel
    pw = sub.add_parser(
        "pick-wheel",
        help="print best prebuilt llama-cpp-python wheel URL for this host",
    )
    from .cpu_features import GPU_VARIANTS, LLAMA_CPP_VERSION, PLATFORMS

    pw.add_argument(
        "--all", action="store_true", help="print full fallback ladder, not just the top pick"
    )
    pw.add_argument(
        "--gpu",
        choices=GPU_VARIANTS,
        help="GPU build instead of CPU (cuda12 = cuda12.4; use cuda12.8+ for RTX 50xx). "
        "Linux: cuda12.x/vulkan/opencl/sycl, Windows: cuda12.4-12.8, macOS arm64: metal",
    )
    pw.add_argument(
        "--platform",
        choices=tuple(PLATFORMS),
        help="target another platform, e.g. linux-x86_64 for a Docker image built on a Mac "
        "(default: this host)",
    )
    pw.add_argument(
        "--version",
        metavar="X.Y.Z",
        help=f"llama-cpp-python version (default: {LLAMA_CPP_VERSION})",
    )
    pw.add_argument(
        "--py",
        metavar="X.Y",
        help="Python version tag for pre-0.3.20 wheels, which were built per CPython "
        "(default: this interpreter's). Newer wheels are py3-none.",
    )
    pw.add_argument(
        "--variant",
        help="force a linux-x86_64 CPU tier instead of probing this host, e.g. "
        "basic_avx2_fma_f16c (see `--all` for the ladder)",
    )
    pw.add_argument(
        "--check",
        action="store_true",
        help="HEAD each URL on the Hub and drop missing ones (needs network; exits 1 "
        "if the top pick is missing)",
    )
    pw.set_defaults(func=_cmd_pick_wheel)

    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in _LLAMA_ALIASES:
        head, tail = _split_alias_argv(argv[1:])
        args = p.parse_args([argv[0], *head])
        args.rest = tail
    else:
        args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
