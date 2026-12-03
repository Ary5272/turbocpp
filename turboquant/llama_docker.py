"""Thin wrapper around ggml-org/llama.cpp's official Docker image.

Replaces the previous git-submodule pin: instead of vendoring a fixed
commit of llama.cpp, we pull the upstream image on first use. The image
ships every llama.cpp binary already built (llama-cli, llama-server,
llama-quantize, llama-perplexity, llama-imatrix, llama-bench, …) plus
the Python conversion scripts (convert_hf_to_gguf.py, etc.).

Trade-offs vs the submodule:
  + always tracks the latest llama.cpp release (no rebase chore)
  + zero compile time (~2 GB image vs ~5 min C++ build)
  + reproducible across hosts (same binaries everywhere)
  + GPU images available (ghcr.io/ggml-org/llama.cpp:full-cuda etc.)
  − requires Docker installed
  − first call pays the image-pull cost (cached afterwards)

Tag selection follows ggml-org's own scheme:
  full       — every tool, CPU only
  full-cuda  — every tool, CUDA backend (run with --gpus all, added for you)
  light      — llama-cli only (smaller)
  server     — llama-server only

We default to `full` for parity with the historical submodule build.

How a call is wired up:
  * The `full` image's ENTRYPOINT is a `tools.sh` dispatcher that only
    understands its own flags (--run, --quantize, …) and exits 0 on
    anything else, so we bypass it with `--entrypoint /app/<tool>`.
  * Arguments that name host files or directories (inputs that exist, or
    outputs such as `out.gguf` whose directory exists) are bind-mounted
    under /host/<absolute host path> and rewritten to that path, so
    `turbocpp quantize ./in.gguf ./out.gguf` just works.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePath

DEFAULT_IMAGE = os.environ.get("TURBOCPP_LLAMA_IMAGE", "ghcr.io/ggml-org/llama.cpp:full")
# Where the binaries and convert scripts live inside the image.
TOOL_DIR = os.environ.get("TURBOCPP_LLAMA_TOOL_DIR", "/app")
# Host paths are mounted at HOST_ROOT + <absolute host path>.
HOST_ROOT = "/host"

# All tools available inside the `full` image. Adding to this list also
# auto-exposes them as `turbocpp <tool>` CLI subcommands.
LLAMA_TOOLS = (
    "llama-cli",
    "llama-server",
    "llama-quantize",
    "llama-perplexity",
    "llama-imatrix",
    "llama-bench",
    "llama-tokenize",
    "llama-embedding",
    "llama-gguf-split",
    "llama-batched-bench",
    "llama-speculative",
    "llama-completion",  # one-shot completion; llama-cli is chat-first upstream
    "convert_hf_to_gguf.py",
)

# Flags whose value is free text or a format word, never a path - left
# untouched even if a file of that name happens to exist.
_TEXT_FLAGS = frozenset(
    {
        "-p",
        "--prompt",
        "-r",
        "--reverse-prompt",
        "--in-prefix",
        "--in-suffix",
        "--grammar",
        "-j",
        "--json-schema",
        "-sys",
        "--system-prompt",
        "--chat-template",
        "-a",
        "--alias",
        "--api-key",
        "--host",
        "--override-kv",
        "-hf",
        "-hfr",
        "--hf-repo",
        "-hff",
        "--hf-file",
        "-hft",
        "--hf-token",
        "-mu",
        "--model-url",
        "--output-format",  # llama-imatrix: gguf|dat, llama-batched-bench: md|jsonl
        "--embd-output-format",  # llama-embedding: array|json|json+|raw
        "--reasoning-format",  # llama-cli/-completion/-server: none|deepseek|...
    }
)
# Flags whose value is an output file that may not exist yet. (llama-perplexity
# writes --kl-divergence-base, alias --save-all-logits, without --kl-divergence
# and reads it with it.)
_OUTPUT_FLAGS = frozenset(
    {"-o", "--outfile", "--output", "--output-file", "--kl-divergence-base", "--save-all-logits"}
)
# Extra text flags for one tool, overriding _OUTPUT_FLAGS: llama-bench's
# -o/-oe choose the format (csv|json|jsonl|md|sql) it prints results in.
_TOOL_TEXT_FLAGS: Mapping[str, frozenset[str]] = {
    "llama-bench": frozenset({"-o", "--output", "-oe", "--output-err"}),
}
# A bare argument with one of these suffixes whose directory exists is
# treated as an output path (e.g. llama-quantize's positional output).
_OUTPUT_SUFFIXES = frozenset(
    {".gguf", ".dat", ".imatrix", ".bin", ".safetensors", ".json", ".jsonl", ".txt", ".csv"}
)


def docker_available() -> bool:
    return shutil.which("docker") is not None


def image_present(image: str) -> bool:
    """Return True if `docker images` lists this tag locally.

    Uses a 5s timeout so a stuck/unreachable docker daemon (e.g. one that's
    starting up, or socket-blocked) doesn't hang `doctor` or `info`."""
    if not docker_available():
        return False
    try:
        r = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return r.returncode == 0


def pull_image(image: str = DEFAULT_IMAGE, *, quiet: bool = False) -> int:
    """Run `docker pull <image>`. Returns docker's exit code."""
    if not docker_available():
        raise RuntimeError("docker not found on PATH — install Docker Desktop or the docker CLI")
    cmd = ["docker", "pull", image]
    return subprocess.call(cmd, stdout=subprocess.DEVNULL if quiet else None)


def resolve_image(image: str | None) -> str:
    """None -> DEFAULT_IMAGE; a bare tag like ':full-cuda' -> that tag of
    the default image's repository; anything else is used as given."""
    if not image:
        return DEFAULT_IMAGE
    if image.startswith(":"):
        repo = DEFAULT_IMAGE.split("@", 1)[0]
        if ":" in repo.rsplit("/", 1)[-1]:
            repo = repo.rsplit(":", 1)[0]
        return repo + image
    return image


def gpu_docker_args(image: str) -> list[str]:
    """Device flags a GPU flavour of the llama.cpp image needs to see the GPU."""
    tag = image.split("@", 1)[0].rsplit("/", 1)[-1].partition(":")[2].lower()
    if "cuda" in tag or "musa" in tag:
        return ["--gpus", "all"]
    if "rocm" in tag:
        return ["--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "video"]
    if "vulkan" in tag or "intel" in tag:
        return ["--device", "/dev/dri"]
    return []


def container_path(host_path: str | os.PathLike[str]) -> str:
    """Where an absolute host path appears inside the container.

    /home/me/models -> /host/home/me/models; C:\\models -> /host/c/models;
    \\\\server\\share\\m -> /host/unc/server/share/m."""
    p = host_path if isinstance(host_path, PurePath) else PurePath(host_path)
    if not p.drive:
        return HOST_ROOT + p.as_posix()
    if len(p.drive) == 2 and p.drive[1] == ":":
        return f"{HOST_ROOT}/{p.drive[0].lower()}/" + p.as_posix()[2:].lstrip("/")
    return f"{HOST_ROOT}/unc/" + p.as_posix().lstrip("/")


def _is_fs_root(p: Path) -> bool:
    return p == Path(p.anchor)


def _host_path(value: str, *, output_hint: bool) -> Path | None:
    """Absolute host path `value` refers to, or None if it isn't a path we
    should mount (flags, URLs, quant types, numbers, missing inputs)."""
    if not value or value.startswith("-") or "://" in value or value.startswith(HOST_ROOT + "/"):
        return None
    try:
        p = Path(value).expanduser()
        if p.exists():
            return p.resolve()
        if output_hint or p.suffix.lower() in _OUTPUT_SUFFIXES:
            full = p.resolve()
            if full.parent.is_dir():
                return full
    except (OSError, ValueError, RuntimeError):
        return None
    return None


def map_host_paths(
    args: Sequence[str], *, skip_prefixes: Sequence[str] = (), tool: str = ""
) -> tuple[list[str], list[str]]:
    """Rewrite host paths in `args` to container paths.

    Returns (new_args, host_dirs_to_mount). Values under one of
    `skip_prefixes` (container paths the caller already mounted, like
    /models) are left alone. `tool`, the binary `args` are for, selects its
    own flag meanings (llama-bench's `-o json` is a format, not a file).
    Raises ValueError for a path whose directory is a filesystem root - we
    won't bind-mount all of `/` into a container."""
    skip = tuple(s.rstrip("/") for s in skip_prefixes if s)
    text_flags = _TEXT_FLAGS | _TOOL_TEXT_FLAGS.get(tool, frozenset())

    def under_skip(v: str) -> bool:
        return any(v == s or v.startswith(s + "/") for s in skip)

    out: list[str] = []
    dirs: set[Path] = set()

    def convert(value: str, output_hint: bool) -> str:
        if under_skip(value):
            return value
        hp = _host_path(value, output_hint=output_hint)
        if hp is None:
            return value
        d = hp if hp.is_dir() else hp.parent
        if _is_fs_root(d):
            raise ValueError(
                f"refusing to mount the filesystem root to reach {value!r}; move it into a "
                "directory or pass --mount host_dir:/some/dir and use the container path"
            )
        dirs.add(d)
        return container_path(hp)

    prev = ""
    for a in args:
        if prev in text_flags:
            out.append(a)
        elif a.startswith("-") and "=" in a:
            flag, _, value = a.partition("=")
            out.append(
                a if flag in text_flags else f"{flag}={convert(value, flag in _OUTPUT_FLAGS)}"
            )
        else:
            out.append(convert(a, prev in _OUTPUT_FLAGS))
        prev = a

    # Drop directories already covered by a mounted ancestor.
    keep = [d for d in sorted(dirs) if not any(o != d and o in d.parents for o in dirs)]
    return out, [str(d) for d in keep]


def build_docker_cmd(
    tool: str,
    args: Sequence[str],
    *,
    image: str | None = None,
    mounts: Mapping[str, str] | None = None,
    ports: Mapping[int, int] | None = None,
    interactive: bool = False,
    extra_docker_args: Sequence[str] = (),
    map_paths: bool = True,
) -> list[str]:
    """The full `docker run …` argv for `tool args…` (see the module doc)."""
    if tool not in LLAMA_TOOLS:
        raise ValueError(f"unknown llama.cpp tool: {tool!r}")
    image = resolve_image(image)

    # (host, container) pairs; the same host dir may appear at two paths.
    vols: list[tuple[str, str]] = [
        (str(Path(host).expanduser().resolve()), ctr) for host, ctr in (mounts or {}).items()
    ]
    targets = [ctr.split(":", 1)[0] for _, ctr in vols]  # minus :ro / :z options
    models_dir = os.environ.get("MODELS_DIR")
    if models_dir and "/models" not in targets:
        vols.append((str(Path(models_dir).expanduser().resolve()), "/models"))
        targets.append("/models")

    fwd = list(args)
    if map_paths:
        fwd, host_dirs = map_host_paths(fwd, skip_prefixes=targets, tool=tool)
        vols += [(d, container_path(d)) for d in host_dirs if (d, container_path(d)) not in vols]
    # Port forwarding only reaches a server that listens on all interfaces.
    if tool == "llama-server" and ports and not any(a.split("=", 1)[0] == "--host" for a in fwd):
        fwd += ["--host", "0.0.0.0"]

    cmd: list[str] = ["docker", "run", "--rm"]
    if interactive:
        cmd.append("-i")
        if sys.stdout.isatty():
            cmd.append("-t")
    for host, ctr in vols:
        cmd += ["-v", f"{host}:{ctr}"]
    for host_p, ctr_p in (ports or {}).items():
        cmd += ["-p", f"{host_p}:{ctr_p}"]
    cmd += gpu_docker_args(image)
    cmd += list(extra_docker_args)
    if tool.endswith(".py"):
        cmd += ["--entrypoint", "python3", image, f"{TOOL_DIR}/{tool}"]
    else:
        cmd += ["--entrypoint", f"{TOOL_DIR}/{tool}", image]
    return cmd + fwd


def run_tool(
    tool: str,
    args: Sequence[str],
    *,
    image: str | None = None,
    mounts: Mapping[str, str] | None = None,
    ports: Mapping[int, int] | None = None,
    interactive: bool = False,
    auto_pull: bool = True,
    extra_docker_args: Sequence[str] = (),
) -> int:
    """Invoke `tool` from the llama.cpp image, forwarding `args`.

    `mounts` is host_path → container_path (always read-write); $MODELS_DIR
    is bound to /models if set, and host paths in `args` are mounted and
    rewritten automatically. Returns the tool's exit code."""
    cmd = build_docker_cmd(
        tool,
        args,
        image=image,
        mounts=mounts,
        ports=ports,
        interactive=interactive,
        extra_docker_args=extra_docker_args,
    )
    if not docker_available():
        raise RuntimeError("docker not found on PATH")
    image = resolve_image(image)
    if auto_pull and not image_present(image):
        print(f"[turbocpp] pulling {image} (first-run, ~2 GB)...", file=sys.stderr)
        if pull_image(image) != 0:
            return 1

    proc = subprocess.Popen(cmd)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        # docker got the same Ctrl-C and forwards it to the container; let it
        # shut down (and --rm clean up) instead of orphaning it.
        try:
            return proc.wait(timeout=15)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            proc.terminate()
            return 130


# Quoting helper for users who want to copy/paste the docker invocation.
def render_docker_cmd(tool: str, args: Sequence[str], **kwargs) -> str:
    """Return the equivalent `docker run …` string without executing it."""
    return " ".join(shlex.quote(p) for p in build_docker_cmd(tool, args, **kwargs))
