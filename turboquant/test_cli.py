"""Tests for the no-runtime-dep parts of the CLI: argument parsing,
cpu_features wheel-URL composition, llama_docker dispatch contract.

These never spawn docker, never load llama-cpp-python, never touch the
network — pure unit tests so they run anywhere `pip install -e .[dev]`
works."""

from __future__ import annotations

import importlib
import os
import re
import sys

import pytest


# ---------------------------------------------------------------------------
# package surface
# ---------------------------------------------------------------------------
def test_lazy_attribute_access_does_not_require_torch(monkeypatch):
    """Importing turboquant must NOT pull in torch — only the rotate
    helpers do, and only on first use. Verify by simulating torch absent."""
    real_import = (
        __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__
    )
    blocked = {"torch", "transformers", "safetensors"}

    def guard(name, *a, **kw):
        if name.split(".")[0] in blocked:
            raise ImportError(f"simulated: {name} not installed")
        return real_import(name, *a, **kw)

    # Force a fresh import of the top-level package.
    for k in list(sys.modules):
        if k.startswith("turboquant"):
            del sys.modules[k]

    monkeypatch.setattr("builtins.__import__", guard)

    import turboquant  # must succeed

    assert turboquant.__version__  # importlib.metadata path
    # Touching the rotation API is what should explode without torch:
    with pytest.raises(ImportError):
        _ = turboquant.rotate_llama_model


def test_version_metadata_path():
    import turboquant

    # Non-empty, non-trivial version string.
    assert isinstance(turboquant.__version__, str)
    assert len(turboquant.__version__) > 0


# ---------------------------------------------------------------------------
# CLI argparse — make sure every subcommand is reachable and rejects bad input
# ---------------------------------------------------------------------------
def test_cli_help_runs():
    from turboquant.cli import main

    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0


def test_cli_no_args_errors():
    from turboquant.cli import main

    with pytest.raises(SystemExit):
        main([])


@pytest.mark.parametrize(
    "sub",
    [
        "rotate",
        "bench",
        "generate",
        "serve",
        "speculative",
        "chat",
        "doctor",
        "info",
        "llama",
        "convert",
        "quantize",
        "perplexity",
        "imatrix",
        "llama-cli",
        "llama-bench",
        "pick-wheel",
        "embed",
        "tokenize",
        "download",
        "list-models",
        "list-templates",
        "quickstart",
        "version",
        "rm-model",
        "config",
    ],
)
def test_each_subcommand_has_help(sub):
    """Argparse should accept `<sub> --help` without error."""
    from turboquant.cli import main

    with pytest.raises(SystemExit) as e:
        main([sub, "--help"])
    assert e.value.code == 0, f"{sub} --help exited {e.value.code}"


@pytest.fixture
def clean_wheel_env(monkeypatch):
    """Wheel URLs honor HF_ENDPOINT / TURBOCPP_WHEEL_REPO; pin the defaults."""
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.delenv("TURBOCPP_WHEEL_REPO", raising=False)


def test_pick_wheel_returns_url(capsys, clean_wheel_env):
    from turboquant.cli import main

    rc = main(["pick-wheel"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "huggingface.co/datasets/AIencoder/" in out
    assert ".whl" in out


def test_pick_wheel_stdout_is_only_urls(capsys, clean_wheel_env):
    """`pip install $(turbocpp pick-wheel)` must see nothing but URLs on
    stdout - the variant note used to be printed there and pip choked on '#'."""
    from turboquant.cli import main

    for argv in (
        ["pick-wheel"],
        ["pick-wheel", "--all"],
        ["pick-wheel", "--gpu", "cuda12", "--platform", "linux-x86_64"],
    ):
        assert main(argv) == 0
        captured = capsys.readouterr()
        lines = captured.out.splitlines()
        assert lines, argv
        assert all(ln.startswith("https://") and ln.endswith(".whl") for ln in lines), lines
        assert captured.err.startswith("#")


def test_pick_wheel_gpu_cuda(capsys, clean_wheel_env):
    from turboquant.cli import main

    rc = main(["pick-wheel", "--gpu", "cuda12", "--platform", "linux-x86_64"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "/linux/x86_64/cuda12.4/" in out
    assert "%2Bcu124_" in out


def test_pick_wheel_gpu_unavailable_on_platform(capsys):
    from turboquant.cli import main

    rc = main(["pick-wheel", "--gpu", "vulkan", "--platform", "windows-x86_64"])
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "no vulkan wheels for windows-x86_64" in captured.err


def test_pick_wheel_py_override(capsys, clean_wheel_env):
    """--py only matters for pre-0.3.20 wheels, which were built per CPython."""
    from turboquant.cli import main

    rc = main(["pick-wheel", "--py", "3.11", "--version", "0.3.16", "--platform", "linux-x86_64"])
    assert rc == 0
    assert "-cp311-cp311-" in capsys.readouterr().out

    rc = main(["pick-wheel", "--py", "3.11", "--platform", "linux-x86_64"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "-py3-none-" in captured.out
    assert "--py ignored" in captured.err


def test_pick_wheel_variant_override(capsys, clean_wheel_env):
    from turboquant.cli import main

    rc = main(["pick-wheel", "--variant", "basic_avx2_fma_f16c", "--platform", "linux-x86_64"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "/cpu-avx2-fma-f16c/" in out
    assert "%2Bbasic_avx2_fma_f16c-" in out
    # Should not contain a more aggressive variant tag.
    assert "basic_avx512" not in out


def test_pick_wheel_variant_rejected_off_linux_x86(capsys):
    from turboquant.cli import main

    rc = main(["pick-wheel", "--variant", "basic_avx2_fma_f16c", "--platform", "macos-arm64"])
    assert rc == 2
    assert "only applies to linux-x86_64" in capsys.readouterr().err


def test_pick_wheel_all_with_variant_is_ladder_from_there(capsys, clean_wheel_env):
    from turboquant.cli import main
    from turboquant.cpu_features import CPU_TIER_NAMES

    rc = main(
        ["pick-wheel", "--all", "--variant", "basic_avx512_fma_f16c", "--platform", "linux-x86_64"]
    )
    assert rc == 0
    lines = capsys.readouterr().out.splitlines()
    start = CPU_TIER_NAMES.index("basic_avx512_fma_f16c")
    assert len(lines) == len(CPU_TIER_NAMES) - start
    assert "%2Bbasic_avx512_fma_f16c-" in lines[0]
    assert "%2Bbasic-" in lines[-1]


def test_pick_wheel_check_drops_missing(capsys, monkeypatch, clean_wheel_env):
    import turboquant.cpu_features as cf
    from turboquant.cli import main

    monkeypatch.setattr(cf, "url_exists", lambda url, timeout=10.0: "%2Bbasic-" in url)
    rc = main(["pick-wheel", "--check", "--all", "--platform", "linux-x86_64"])
    assert rc == 1  # top pick "missing"
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        ln for ln in captured.out.splitlines() if "%2Bbasic-" in ln
    ]
    assert "missing (404)" in captured.err

    monkeypatch.setattr(cf, "url_exists", lambda url, timeout=10.0: True)
    assert main(["pick-wheel", "--check", "--platform", "linux-x86_64"]) == 0


# ---------------------------------------------------------------------------
# cpu_features
# ---------------------------------------------------------------------------
def test_cpu_features_url_format(clean_wheel_env):
    from turboquant.cpu_features import best_wheel_url, candidate_urls

    url = best_wheel_url()
    assert url.startswith("https://huggingface.co/datasets/AIencoder/")
    assert "TurboCpp_Wheels" in url or "llama-cpp-wheels" in url
    assert re.search(r"-(py3-none|cp3\d+-cp3\d+)-", url), "Python tag missing"
    assert url.endswith(".whl")
    # Ladder is nonempty + the first entry equals the chosen one
    assert candidate_urls()[0] == url


@pytest.mark.parametrize(
    "plat, expected",
    [
        (
            "linux-x86_64",
            "linux/x86_64/cpu-avx2-fma-f16c/0.3.36/"
            "llama_cpp_python-0.3.36%2Bbasic_avx2_fma_f16c-py3-none-manylinux_2_31_x86_64.whl",
        ),
        (
            "linux-aarch64",
            "linux/aarch64/cpu/0.3.36/llama_cpp_python-0.3.36-py3-none-"
            "manylinux2014_aarch64.manylinux_2_17_aarch64.whl",
        ),
        (
            "windows-x86_64",
            "windows/x86_64/cpu/0.3.36/llama_cpp_python-0.3.36-py3-none-win_amd64.whl",
        ),
        (
            "macos-arm64",
            "macos/arm64/metal/0.3.36/llama_cpp_python-0.3.36-py3-none-macosx_11_0_arm64.whl",
        ),
    ],
)
def test_wheel_url_matches_mirror_layout(plat, expected, clean_wheel_env, monkeypatch):
    """Paths as they exist in AIencoder/llama-cpp-wheels (checked by hand
    against the dataset; `turbocpp pick-wheel --check` re-verifies live)."""
    import turboquant.cpu_features as cf

    # A foreign --platform gets the platform's default build, not a host probe.
    monkeypatch.setattr(cf, "host_platform", lambda: "linux-riscv64")
    url = cf.best_wheel_url(plat=plat, version="0.3.36")
    assert (
        url == "https://huggingface.co/datasets/AIencoder/llama-cpp-wheels/resolve/main/" + expected
    )


@pytest.mark.parametrize(
    "backend, plat, fragment",
    [
        (
            "cuda12",
            "linux-x86_64",
            "/cuda12.4/0.3.36/llama_cpp_python-0.3.36%2Bcu124_avx2_fma_f16c-",
        ),
        (
            "cuda12.8",
            "linux-x86_64",
            "/cuda12.8/0.3.36/llama_cpp_python-0.3.36%2Bcu128_avx2_fma_f16c-",
        ),
        ("vulkan", "linux-x86_64", "/vulkan/0.3.36/llama_cpp_python-0.3.36%2Bvulkan-py3-none-"),
        (
            "cuda12.6",
            "windows-x86_64",
            "/cuda12.6/0.3.36/llama_cpp_python-0.3.36%2Bcu126-py3-none-win",
        ),
        ("metal", "macos-arm64", "/macos/arm64/metal/0.3.36/"),
    ],
)
def test_gpu_wheel_url_layout(backend, plat, fragment, clean_wheel_env, monkeypatch):
    import turboquant.cpu_features as cf

    monkeypatch.setattr(cf, "host_platform", lambda: "linux-riscv64")
    assert fragment in cf.gpu_wheel_url(backend, plat=plat, version="0.3.36")


def test_pre_0320_wheels_are_per_cpython(clean_wheel_env):
    from turboquant.cpu_features import best_wheel_url

    url = best_wheel_url(
        variant="basic_avx2_fma_f16c", py_version="3.12", version="0.3.16", plat="linux-x86_64"
    )
    assert url.endswith(
        "/cpu-avx2-fma-f16c/0.3.16/"
        "llama_cpp_python-0.3.16%2Bbasic_avx2_fma_f16c-cp312-cp312-manylinux_2_31_x86_64.whl"
    )


def test_wheel_repo_env_override(monkeypatch):
    from turboquant.cpu_features import best_wheel_url

    monkeypatch.setenv("TURBOCPP_WHEEL_REPO", "someone/my-mirror")
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.example/")
    url = best_wheel_url(plat="windows-x86_64")
    assert url.startswith(
        "https://hf-mirror.example/datasets/someone/my-mirror/resolve/main/windows/"
    )


@pytest.mark.parametrize(
    "flags, tier",
    [
        (set(), "basic_avx2_fma_f16c"),  # unreadable flags: assume a modern CPU
        ({"sse4_2"}, "basic"),
        ({"avx"}, "basic_avx"),
        ({"avx", "f16c"}, "basic_avx_f16c"),
        ({"avx", "avx2", "fma"}, "basic_avx"),  # AVX2 without F16C is rare; fall back safely
        ({"avx", "avx2", "fma", "f16c"}, "basic_avx2_fma_f16c"),
        ({"avx", "avx2", "fma", "f16c", "avx_vnni"}, "basic_avx2_fma_f16c_avxvnni"),
        # Cascade Lake: AVX-512 + VNNI but no VBMI -> the plain AVX-512 build.
        (
            {
                "avx",
                "avx2",
                "fma",
                "f16c",
                "avx512f",
                "avx512cd",
                "avx512vl",
                "avx512dq",
                "avx512bw",
                "avx512_vnni",
            },
            "basic_avx512_fma_f16c",
        ),
        # Ice Lake / Zen 4, spelled the way /proc/cpuinfo spells it
        # (`avx512vbmi` has no underscore, `avx512_vnni` does).
        (
            {
                "avx",
                "avx2",
                "fma",
                "f16c",
                "avx512f",
                "avx512cd",
                "avx512vl",
                "avx512dq",
                "avx512bw",
                "avx512_vnni",
                "avx512vbmi",
            },
            "basic_avx512_fma_f16c_vnni_vbmi",
        ),
        # Sapphire Rapids.
        (
            {
                "avx",
                "avx2",
                "fma",
                "f16c",
                "avx512f",
                "avx512cd",
                "avx512vl",
                "avx512dq",
                "avx512bw",
                "avx512_vnni",
                "avx512vbmi",
                "avx512_bf16",
                "amx_tile",
                "amx_int8",
                "amx_bf16",
            },
            "basic_avx512_fma_f16c_vnni_vbmi_bf16_amx",
        ),
        # py-cpuinfo spelling (no underscores) works too.
        (
            {
                "avx",
                "avx2",
                "fma",
                "f16c",
                "avx512f",
                "avx512cd",
                "avx512vl",
                "avx512dq",
                "avx512bw",
                "avx512vnni",
                "avx512vbmi",
            },
            "basic_avx512_fma_f16c_vnni_vbmi",
        ),
        # Xeon Phi: AVX-512F without BW/VL/DQ can't run the AVX-512 builds.
        ({"avx", "avx2", "fma", "f16c", "avx512f", "avx512cd"}, "basic_avx2_fma_f16c"),
    ],
)
def test_cpu_tier_detection(flags, tier):
    from turboquant.cpu_features import detect_cpu_tier

    assert detect_cpu_tier(flags) == tier


def test_detected_tiers_are_all_published():
    """Every tier detection can return must map to a real build folder."""
    from turboquant.cpu_features import CPU_TIER_NAMES, wheel_url

    for tier in CPU_TIER_NAMES:
        url = wheel_url(tier, plat="linux-x86_64", version="0.3.36")
        folder = url.split("/linux/x86_64/")[1].split("/")[0]
        assert folder == ("cpu" if tier == "basic" else "cpu-" + tier[6:].replace("_", "-"))


def test_intel_mac_has_no_prebuilt_wheel(monkeypatch):
    import turboquant.cpu_features as cf

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    with pytest.raises(cf.NoWheelError, match="macos-x86_64"):
        cf.best_wheel_url()


def test_cpu_features_invalid_gpu_raises():
    from turboquant.cpu_features import gpu_wheel_url

    with pytest.raises(ValueError):
        gpu_wheel_url("not-a-backend")


# ---------------------------------------------------------------------------
# llama_docker — dispatch logic without actually invoking docker
# ---------------------------------------------------------------------------
def test_llama_tools_list_complete():
    from turboquant.llama_docker import LLAMA_TOOLS

    # Every tool we surface as a CLI alias must be in the canonical list.
    expected = {
        "llama-cli",
        "llama-server",
        "llama-quantize",
        "llama-perplexity",
        "llama-imatrix",
        "llama-bench",
        "convert_hf_to_gguf.py",
        "llama-speculative",
    }
    assert expected.issubset(set(LLAMA_TOOLS))


@pytest.mark.parametrize(
    "args_obj,expected",
    [
        # All defaults: only temperature/top_p forwarded.
        (
            type(
                "A",
                (),
                {
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "top_k": 0,
                    "min_p": 0.0,
                    "repeat_penalty": 0.0,
                },
            ),
            {"temperature": 0.7, "top_p": 0.95},
        ),
        # All set.
        (
            type(
                "A",
                (),
                {
                    "temperature": 0.5,
                    "top_p": 0.9,
                    "top_k": 40,
                    "min_p": 0.05,
                    "repeat_penalty": 1.1,
                },
            ),
            {
                "temperature": 0.5,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": 0.05,
                "repeat_penalty": 1.1,
            },
        ),
        # No attributes at all - returns empty dict.
        (type("A", (), {}), {}),
    ],
)
def test_sampling_kwargs(args_obj, expected):
    """_sampling_kwargs only forwards knobs the user actually set."""
    from turboquant.cli import _sampling_kwargs

    assert _sampling_kwargs(args_obj) == expected


@pytest.mark.parametrize(
    "n,expected",
    [
        (0, "0 B"),
        (512, "512 B"),
        (999, "999 B"),
        (1024, "1.0 KB"),
        (1_500_000, "1.5 MB"),
        (4_625_000_000, "4.6 GB"),
    ],
)
def test_human_size(n, expected):
    from turboquant.cli import _human_size

    assert _human_size(n) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, None),
        ([], None),
        ([""], None),  # filter empty
        (["", ""], None),
        (["</s>"], ["</s>"]),
        (["", "STOP", ""], ["STOP"]),
    ],
)
def test_stop_list(raw, expected):
    """_stop_list drops empty strings + collapses to None when empty."""
    from turboquant.cli import _stop_list

    args = type("A", (), {"stop": raw})
    assert _stop_list(args) == expected


def test_cache_dir_respects_xdg_cache_home(tmp_path, monkeypatch):
    """cache_dir() should follow XDG_CACHE_HOME like every other helper."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    from turboquant.config import cache_dir, state_dir

    assert cache_dir() == tmp_path / "turbocpp" / "models"
    assert state_dir() == tmp_path / "turbocpp"


def test_info_field_extracts_scalar(capsys):
    from turboquant.cli import main

    rc = main(["info", "--field", "cpu_variant"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    # No JSON wrapping for scalars, so the value is printed bare.
    assert "{" not in out
    assert "}" not in out


def test_info_field_dotted_path(capsys):
    from turboquant.cli import main

    # turbocpp is always a string scalar; cpu_variant is too.
    rc = main(["info", "--field", "platform"])
    assert rc == 0
    assert capsys.readouterr().out.strip()


def test_info_field_unknown_returns_2(capsys):
    from turboquant.cli import main

    rc = main(["info", "--field", "nonexistent_xyz"])
    assert rc == 2


def test_chat_history_file_path(monkeypatch, tmp_path):
    """Chat history sidecar lives at <state_dir>/chat-<sha1[:12]>.json - the
    sha1 keys per-model, so swapping models doesn't clobber history."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    import hashlib

    from turboquant.config import state_dir

    expected_dir = tmp_path / "turbocpp"
    assert state_dir() == expected_dir
    # Verify the prefix the chat command uses to derive history filenames.
    h = hashlib.sha1(b"/abs/foo.gguf").hexdigest()[:12]
    expected = expected_dir / f"chat-{h}.json"
    # Just sanity-check the format - the actual logic is in _cmd_chat which
    # we don't exercise here (would need llama_cpp).
    assert expected.name.startswith("chat-")
    assert expected.suffix == ".json"


def test_default_image_env_override(monkeypatch):
    """TURBOCPP_LLAMA_IMAGE should override the baked-in default."""
    monkeypatch.setenv("TURBOCPP_LLAMA_IMAGE", "ghcr.io/ggml-org/llama.cpp:full-cuda")
    # llama_docker reads the env at module-import time; force a reimport.
    import importlib

    import turboquant.llama_docker as ld

    importlib.reload(ld)
    try:
        assert ld.DEFAULT_IMAGE == "ghcr.io/ggml-org/llama.cpp:full-cuda"
    finally:
        # Restore so subsequent tests see the real default.
        monkeypatch.delenv("TURBOCPP_LLAMA_IMAGE", raising=False)
        importlib.reload(ld)


def test_render_docker_cmd_well_formed(tmp_path):
    from turboquant.llama_docker import render_docker_cmd

    cmd = render_docker_cmd(
        "llama-cli",
        ["-m", "/models/x.gguf", "-p", "hi"],
        mounts={str(tmp_path): "/models"},
    )
    # All shell-safe (shlex.quote applied), correct image, correct tool.
    assert cmd.startswith("docker run --rm")
    assert "ghcr.io/ggml-org/llama.cpp" in cmd
    assert "llama-cli" in cmd
    assert "/models/x.gguf" in cmd


def test_run_tool_rejects_unknown():
    from turboquant.llama_docker import run_tool

    with pytest.raises(ValueError):
        run_tool("not-a-tool", [])


def test_docker_cmd_bypasses_tools_sh_entrypoint(monkeypatch):
    """The `full` image's ENTRYPOINT is tools.sh, which exits 0 on an
    unknown first arg - so the tool must be the entrypoint itself."""
    monkeypatch.delenv("MODELS_DIR", raising=False)
    from turboquant.llama_docker import DEFAULT_IMAGE, build_docker_cmd

    cmd = build_docker_cmd("llama-bench", ["--help"])
    i = cmd.index("--entrypoint")
    assert cmd[i : i + 4] == ["--entrypoint", "/app/llama-bench", DEFAULT_IMAGE, "--help"]

    cmd = build_docker_cmd("convert_hf_to_gguf.py", ["--help"])
    i = cmd.index("--entrypoint")
    assert cmd[i : i + 5] == [
        "--entrypoint",
        "python3",
        DEFAULT_IMAGE,
        "/app/convert_hf_to_gguf.py",
        "--help",
    ]


def _volumes(cmd):
    return [cmd[i + 1] for i, c in enumerate(cmd) if c == "-v"]


def test_docker_cmd_mounts_and_rewrites_host_paths(tmp_path, monkeypatch):
    monkeypatch.delenv("MODELS_DIR", raising=False)
    from turboquant.llama_docker import build_docker_cmd, container_path

    real = tmp_path.resolve()
    (real / "in.gguf").write_bytes(b"GGUF")
    monkeypatch.chdir(real)
    # relative input, absolute output that doesn't exist yet, quant type
    cmd = build_docker_cmd("llama-quantize", ["in.gguf", str(real / "out.gguf"), "Q4_K_M"])
    ctr = container_path(real)
    assert _volumes(cmd) == [f"{real}:{ctr}"]
    assert cmd[-3:] == [f"{ctr}/in.gguf", f"{ctr}/out.gguf", "Q4_K_M"]


def test_docker_cmd_path_rewrite_rules(tmp_path, monkeypatch):
    monkeypatch.delenv("MODELS_DIR", raising=False)
    from turboquant.llama_docker import build_docker_cmd, container_path

    real = tmp_path.resolve()
    (real / "m.gguf").write_bytes(b"GGUF")
    (real / "hf-model").mkdir()
    monkeypatch.chdir(real)
    ctr = container_path(real)

    # Prompt text is never treated as a path, even if such a file exists.
    cmd = build_docker_cmd("llama-cli", ["-m", "m.gguf", "-p", "m.gguf", "-n", "8"])
    assert cmd[-6:] == ["-m", f"{ctr}/m.gguf", "-p", "m.gguf", "-n", "8"]

    # --flag=value form, and an extension-less output after -o.
    cmd = build_docker_cmd(
        "convert_hf_to_gguf.py", ["hf-model", f"--outfile={real / 'x.gguf'}", "-o", "prefix"]
    )
    assert cmd[-4:] == [f"{ctr}/hf-model", f"--outfile={ctr}/x.gguf", "-o", f"{ctr}/prefix"]
    # hf-model/ is inside the cwd mount, so only one volume.
    assert _volumes(cmd) == [f"{real}:{ctr}"]

    # Paths under an explicit mount target are the user's business.
    cmd = build_docker_cmd("llama-cli", ["-m", "/models/x.gguf"], mounts={str(real): "/models"})
    assert cmd[-2:] == ["-m", "/models/x.gguf"]
    assert _volumes(cmd) == [f"{real}:/models"]


def test_docker_cmd_maps_kl_divergence_logits_file(tmp_path, monkeypatch):
    """`perplexity --kl-divergence-base f` (alias --save-all-logits) writes f
    (it doesn't exist yet, and has no telltale suffix); with --kl-divergence
    it reads it back."""
    monkeypatch.delenv("MODELS_DIR", raising=False)
    from turboquant.llama_docker import build_docker_cmd, container_path

    real = tmp_path.resolve()
    (real / "m.gguf").write_bytes(b"GGUF")
    monkeypatch.chdir(real)
    ctr = container_path(real)
    cmd = build_docker_cmd("llama-perplexity", ["-m", "m.gguf", "--kl-divergence-base", "b.kld"])
    assert cmd[-2:] == ["--kl-divergence-base", f"{ctr}/b.kld"]
    cmd = build_docker_cmd("llama-perplexity", ["-m", "m.gguf", "--save-all-logits", "b.kld"])
    assert cmd[-2:] == ["--save-all-logits", f"{ctr}/b.kld"]
    (real / "b.kld").write_bytes(b"_logits_")
    cmd = build_docker_cmd(
        "llama-perplexity", ["-m", "m.gguf", "--kl-divergence-base=b.kld", "--kl-divergence"]
    )
    assert cmd[-2:] == [f"--kl-divergence-base={ctr}/b.kld", "--kl-divergence"]


@pytest.mark.parametrize(
    "argv",
    [
        # llama-bench's -o/-oe pick the format of its results, not a file.
        ["llama-bench", "-o", "json"],
        ["llama-bench", "--output", "csv"],
        ["llama-bench", "--output=md"],
        ["llama-bench", "-oe", "jsonl"],
        ["llama-bench", "--output-err=sql"],
        ["llama-imatrix", "--output-format", "dat"],
        ["llama-batched-bench", "--output-format=jsonl"],
        ["llama-embedding", "--embd-output-format", "json"],
        ["llama-server", "--reasoning-format", "none"],
    ],
    ids=" ".join,
)
def test_docker_cmd_keeps_format_words(argv, tmp_path, monkeypatch):
    """A format word is passed on as given and adds no mount, even with a
    file of that name in the cwd. (llama-bench itself rejects the
    `--output=md` form; that error is its to report.)"""
    monkeypatch.delenv("MODELS_DIR", raising=False)
    from turboquant.llama_docker import build_docker_cmd, container_path

    tool, *fmt = argv
    real = tmp_path.resolve()
    (real / "models").mkdir()
    (real / "models" / "m.gguf").write_bytes(b"GGUF")
    for name in ("csv", "json", "jsonl", "md", "sql", "dat", "none"):
        (real / name).write_text("")
    monkeypatch.chdir(real)
    ctr = container_path(real / "models")
    cmd = build_docker_cmd(tool, ["-m", "models/m.gguf", *fmt])
    assert cmd[-2 - len(fmt) :] == ["-m", f"{ctr}/m.gguf", *fmt]
    assert _volumes(cmd) == [f"{real / 'models'}:{ctr}"]


@pytest.mark.parametrize("tool", ["llama-imatrix", "llama-cli"])
def test_docker_cmd_still_maps_output_file_flags(tool, tmp_path, monkeypatch):
    """Where -o / --output / --output-file name a file (llama-imatrix,
    llama-cli), a new one is still mounted and rewritten, suffix or not."""
    monkeypatch.delenv("MODELS_DIR", raising=False)
    from turboquant.llama_docker import build_docker_cmd, container_path

    real = tmp_path.resolve()
    monkeypatch.chdir(real)
    ctr = container_path(real)
    cmd = build_docker_cmd(tool, ["-o", "out.gguf"])
    assert cmd[-2:] == ["-o", f"{ctr}/out.gguf"]
    assert _volumes(cmd) == [f"{real}:{ctr}"]
    # The words that are llama-bench formats are file names here.
    cmd = build_docker_cmd(tool, ["--output", "json", "--output-file=md"])
    assert cmd[-3:] == ["--output", f"{ctr}/json", f"--output-file={ctr}/md"]


def test_docker_cmd_refuses_to_mount_filesystem_root():
    from turboquant.llama_docker import map_host_paths

    with pytest.raises(ValueError, match="filesystem root"):
        map_host_paths([os.path.abspath(os.sep) + "turbocpp-nonexistent-out.gguf"])


def test_docker_cmd_gpu_image_shorthand(monkeypatch):
    monkeypatch.delenv("MODELS_DIR", raising=False)
    from turboquant.llama_docker import build_docker_cmd, resolve_image

    assert resolve_image(":full-cuda") == "ghcr.io/ggml-org/llama.cpp:full-cuda"
    assert resolve_image(None) == resolve_image("") == "ghcr.io/ggml-org/llama.cpp:full"
    cmd = build_docker_cmd("llama-bench", [], image=":full-cuda")
    assert cmd[cmd.index("--gpus") + 1] == "all"
    assert "ghcr.io/ggml-org/llama.cpp:full-cuda" in cmd
    assert "--gpus" not in build_docker_cmd("llama-bench", [])


def test_docker_cmd_server_listens_on_all_interfaces_when_published(monkeypatch):
    monkeypatch.delenv("MODELS_DIR", raising=False)
    from turboquant.llama_docker import build_docker_cmd

    cmd = build_docker_cmd("llama-server", ["--port", "8080"], ports={8080: 8080})
    assert cmd[-2:] == ["--host", "0.0.0.0"]
    cmd = build_docker_cmd("llama-server", ["--host=127.0.0.1"], ports={8080: 8080})
    assert cmd[-1] == "--host=127.0.0.1"


def test_quantize_dry_run_needs_no_docker(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("MODELS_DIR", raising=False)
    import shutil as _shutil

    from turboquant.cli import main
    from turboquant.llama_docker import container_path

    monkeypatch.setattr(_shutil, "which", lambda name: None)  # no docker on PATH
    real = tmp_path.resolve()
    (real / "in.gguf").write_bytes(b"GGUF")
    rc = main(
        [
            "quantize",
            "--dry-run",
            "--mount",
            f"{real}:/data:ro",
            str(real / "in.gguf"),
            str(real / "out.gguf"),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "defaulting to Q4_K_M" in captured.err
    out = captured.out.strip()
    assert out.startswith("docker run --rm")
    assert "--entrypoint /app/llama-quantize" in out
    assert out.endswith(f"{container_path(real)}/out.gguf Q4_K_M") or out.endswith(
        f"{container_path(real)}/out.gguf' Q4_K_M"
    )
    assert f"{real}:/data:ro" in out or f"'{real}:/data:ro'" in out


def test_llama_passthrough_bad_mount(capsys):
    from turboquant.cli import main

    assert main(["quantize", "--dry-run", "--mount", "nocolon", "a", "b"]) == 2
    assert "bad --mount" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# new helpers — _msgs_to_markdown, _resolve_prompt
# ---------------------------------------------------------------------------
def test_msgs_to_markdown_renders_roles():
    from turboquant.cli import _msgs_to_markdown

    md = _msgs_to_markdown(
        [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hi back"},
        ]
    )
    assert "## system" in md
    assert "## user" in md
    assert "## assistant" in md
    assert "be terse" in md
    assert "hi back" in md


def test_resolve_prompt_prefers_inline(monkeypatch):
    from turboquant.cli import _resolve_prompt

    class A:
        prompt = "inline"
        prompt_file = None

    assert _resolve_prompt(A) == "inline"


def test_resolve_prompt_reads_file(tmp_path):
    from turboquant.cli import _resolve_prompt

    f = tmp_path / "p.txt"
    f.write_text("from-disk", encoding="utf-8")

    class A:
        prompt = None
        prompt_file = str(f)

    assert _resolve_prompt(A) == "from-disk"


def test_generate_requires_some_prompt(monkeypatch):
    """No -p, no -f, and stdin is a TTY → SystemExit."""
    from turboquant.cli import _resolve_prompt

    class A:
        prompt = None
        prompt_file = None

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    with pytest.raises(SystemExit):
        _resolve_prompt(A)


def test_build_grammar_missing_path_friendly_error(monkeypatch, tmp_path):
    """_build_grammar should refuse a non-existent --grammar path with a
    SystemExit naming the file, not a cryptic upstream parser error."""
    import sys
    import types

    # Stub llama_cpp so the helper can reach the file-existence check
    # without needing the real package.
    fake = types.ModuleType("llama_cpp")
    fake.LlamaGrammar = type("LlamaGrammar", (), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)

    from turboquant.cli import _build_grammar

    class A:
        grammar = str(tmp_path / "no_such_file.gbnf")
        json_schema = None

    with pytest.raises(SystemExit) as e:
        _build_grammar(A)
    assert "no_such_file.gbnf" in str(e.value)


def test_build_grammar_warns_on_both_set(monkeypatch, tmp_path, capsys):
    """When both --grammar and --json-schema are passed, --grammar wins
    and a stderr warning fires. Catches user mistakes early."""
    import sys
    import types

    fake = types.ModuleType("llama_cpp")

    class FakeGrammar:
        @staticmethod
        def from_string(_):
            return "ok-grammar"

    fake.LlamaGrammar = FakeGrammar  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)

    g_path = tmp_path / "g.gbnf"
    g_path.write_text('root ::= "x"', encoding="utf-8")
    s_path = tmp_path / "s.json"
    s_path.write_text("{}", encoding="utf-8")
    g_str, s_str = str(g_path), str(s_path)

    from turboquant.cli import _build_grammar

    class A:
        grammar = g_str
        json_schema = s_str

    result = _build_grammar(A)
    err = capsys.readouterr().err
    assert "warning" in err.lower()
    assert "--grammar" in err
    assert result == "ok-grammar"  # grammar took precedence


def test_build_grammar_invalid_json_schema_friendly_error(monkeypatch, tmp_path):
    """_build_grammar should refuse malformed JSON with a SystemExit naming
    the file."""
    import sys
    import types

    fake = types.ModuleType("llama_cpp")
    fake.LlamaGrammar = type("LlamaGrammar", (), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)

    schema = tmp_path / "bad.json"
    schema.write_text("{ this is not valid json }", encoding="utf-8")

    from turboquant.cli import _build_grammar

    class A:
        grammar = None
        json_schema = str(schema)

    with pytest.raises(SystemExit) as e:
        _build_grammar(A)
    assert "bad.json" in str(e.value)


def test_generate_logprobs_flag_parsed():
    from turboquant.cli import main

    with pytest.raises(SystemExit) as e:
        main(["generate", "--help"])
    assert e.value.code == 0


def test_serve_api_key_flag_parsed():
    from turboquant.cli import main

    with pytest.raises(SystemExit) as e:
        main(["serve", "--help"])
    assert e.value.code == 0


def test_embed_normalize_flag_parsed():
    from turboquant.cli import main

    with pytest.raises(SystemExit) as e:
        main(["embed", "--help"])
    assert e.value.code == 0


def test_list_models_runs_without_runtime(capsys, tmp_path, monkeypatch):
    """list-models should not require llama-cpp-python."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    from turboquant.cli import main

    rc = main(["list-models"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "alias" in out.lower() or "no aliases" in out.lower()


# ---------------------------------------------------------------------------
# config.py — TOML loader, model-alias resolution
# ---------------------------------------------------------------------------
def test_config_missing_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    from turboquant import config as cfg

    importlib.reload(cfg)  # re-evaluate config_path()
    assert cfg.load() == {}
    assert cfg.defaults_for("generate") == {}
    assert cfg.resolve_model("anything") == "anything"


def test_config_defaults_for_handles_malformed(tmp_path, monkeypatch):
    """A typo'd `defaults.<subcommand>` (scalar instead of table) must
    not crash defaults_for - we just ignore it."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg = tmp_path / "turbocpp" / "config.toml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        '[defaults]\nthreads = 4\ngenerate = "oops a string instead of a table"\n',
        encoding="utf-8",
    )
    from turboquant.config import defaults_for

    out = defaults_for("generate")
    assert out == {"threads": 4}


def test_config_loads_and_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    p = tmp_path / "turbocpp" / "config.toml"
    p.parent.mkdir()
    p.write_text(
        "[defaults]\n"
        "threads = 8\n"
        "[defaults.generate]\n"
        "temperature = 0.4\n"
        "threads = 16\n"  # generate override should win
        "[defaults.serve]\n"
        'host = "0.0.0.0"\n'
        "port = 9090\n"
        "[models]\n"
        'tiny = "/models/tiny.gguf"\n',
        encoding="utf-8",
    )
    from turboquant import config as cfg

    importlib.reload(cfg)
    g = cfg.defaults_for("generate")
    assert g["temperature"] == 0.4
    assert g["threads"] == 16
    s = cfg.defaults_for("serve")
    assert s["host"] == "0.0.0.0"
    assert s["port"] == 9090
    assert s["threads"] == 8  # global default wins where serve doesn't override
    assert cfg.resolve_model("tiny") == "/models/tiny.gguf"
    assert cfg.resolve_model("/literal/path.gguf") == "/literal/path.gguf"


# ---------------------------------------------------------------------------
# Apple Silicon / arm64 detection
# ---------------------------------------------------------------------------
def test_apple_silicon_returns_metal_variant(monkeypatch, clean_wheel_env):
    import turboquant.cpu_features as cf

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    assert cf.detect_variant() == "metal"
    # Wheel URL should include the arm64 mac platform tag.
    url = cf.best_wheel_url()
    assert "/macos/arm64/metal/" in url
    assert "macosx_11_0_arm64" in url
    # Candidate ladder is just the one entry on non-x86.
    assert cf.candidate_urls() == [url]


def test_linux_aarch64_uses_generic_cpu_build(monkeypatch, clean_wheel_env):
    """The mirror has a single aarch64 build (no NEON/SVE split)."""
    import turboquant.cpu_features as cf

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    monkeypatch.setattr(cf, "_cpu_flags", lambda: {"sve2"})
    assert cf.detect_variant() == "cpu"
    url = cf.best_wheel_url()
    assert "/linux/aarch64/cpu/" in url
    assert url.endswith("manylinux2014_aarch64.manylinux_2_17_aarch64.whl")
    assert cf.candidate_urls() == [url]


# ---------------------------------------------------------------------------
# generate / chat new flags reach argparse without errors
# ---------------------------------------------------------------------------
def test_generate_accepts_new_flags():
    from turboquant.cli import main

    # Doesn't actually run (no model file) — we rely on argparse parsing
    # the args before the command function is invoked.
    with pytest.raises(SystemExit):
        # missing -m: argparse exit 2.
        main(["generate", "-p", "hi", "--seed", "42", "--stop", "</s>"])


def test_chat_accepts_new_flags():
    from turboquant.cli import main

    with pytest.raises(SystemExit):
        main(["chat", "--seed", "7", "--stop", "STOP", "--grammar", "/tmp/x"])


# ---------------------------------------------------------------------------
# v0.10 additions
# ---------------------------------------------------------------------------
def test_root_version_flag(capsys):
    """`turbocpp --version` prints version and exits 0."""
    from turboquant.cli import main

    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    # argparse's --version exits 0 with the version on stdout; we just
    # confirm it didn't error and produced some output.
    captured = capsys.readouterr()
    assert "turbocpp" in (captured.out + captured.err)


def test_version_subcommand_prints(capsys):
    from turboquant.cli import main

    rc = main(["version"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    # Either real version or the "0.0.0+source" fallback.
    assert out, "version subcommand printed nothing"


def test_rm_model_dry_run_handles_empty_cache(monkeypatch, tmp_path, capsys):
    """rm-model with no cache directory should not crash."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    from turboquant.cli import main

    rc = main(["rm-model", "--all", "--dry-run"])
    assert rc == 0


def test_runtime_probe_torch_status_handles_missing(monkeypatch):
    """torch_status should report installed=False without raising when
    torch isn't installed.

    Implementation: assign sys.modules['torch'] = None - Python's import
    system treats that as 'definitely unavailable' and raises
    ModuleNotFoundError on `import torch`. monkeypatch.setitem auto-restores
    the real entry on test teardown, so other tests that genuinely need
    torch are unaffected. We deliberately do NOT call `del sys.modules['torch']`
    or re-import torch from scratch - that triggers RuntimeError because
    torch's C-extension module-init code is not idempotent.
    """
    import sys

    monkeypatch.setitem(sys.modules, "torch", None)

    from turboquant.runtime_probe import torch_status

    s = torch_status()
    assert s == {"installed": False}


def test_runtime_probe_keys_are_stable():
    """info + doctor both depend on these keys; downstream JSON parsers
    might too — guard against accidental rename."""
    from turboquant.runtime_probe import collect_runtime_topology

    info = collect_runtime_topology()
    expected = {
        "turbocpp",
        "python",
        "platform",
        "cpu_variant",
        "best_wheel_url",
        "docker_present",
        "llama_image",
        "llama_image_pulled",
        "llama_cpp",
        "torch",
        "gpu",
    }
    assert expected.issubset(info.keys()), f"missing keys: {expected - info.keys()}"


def test_open_llama_passes_n_gpu_layers(monkeypatch, tmp_path):
    """_open_llama should forward --n-gpu-layers when set, omit when 0.

    Works whether or not llama_cpp is actually installed: we install a
    fake module into sys.modules before _open_llama's deferred import."""
    import sys
    import types

    captured = {}

    class FakeLlama:
        def __init__(self, **kw):
            captured.update(kw)

    fake_mod = types.ModuleType("llama_cpp")
    fake_mod.Llama = FakeLlama  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_mod)

    # Stub `from .config import resolve_model` to a passthrough.
    import turboquant.config as _cfg

    monkeypatch.setattr(_cfg, "resolve_model", lambda x: x)

    # _open_llama now pre-checks the model_path exists. Create a fake file.
    fake_gguf = tmp_path / "x.gguf"
    fake_gguf.write_bytes(b"")

    from turboquant.cli import _open_llama

    # --- skip case (ngl=0)
    class A0:
        model = str(fake_gguf)
        ctx = 512
        threads = 0
        seed = 0
        n_gpu_layers = 0

    _open_llama(A0)
    assert "n_gpu_layers" not in captured

    captured.clear()

    # --- include case (ngl=99)
    class A1:
        model = str(fake_gguf)
        ctx = 512
        threads = 0
        seed = 0
        n_gpu_layers = 99

    _open_llama(A1)
    assert captured.get("n_gpu_layers") == 99


def test_open_llama_friendly_error_when_model_missing(monkeypatch):
    """Missing model should raise SystemExit naming the path - not
    llama_cpp's opaque internal 'failed to load' error."""
    import sys
    import types

    fake_mod = types.ModuleType("llama_cpp")
    fake_mod.Llama = type("Llama", (), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_mod)
    import turboquant.config as _cfg

    monkeypatch.setattr(_cfg, "resolve_model", lambda x: x)

    from turboquant.cli import _open_llama

    class A:
        model = "/no/such/model.gguf"
        ctx = 512
        threads = 0
        seed = 0
        n_gpu_layers = 0

    with pytest.raises(SystemExit) as e:
        _open_llama(A)
    assert "/no/such/model.gguf" in str(e.value)


def test_generate_jsonl_format_flag_parsed():
    from turboquant.cli import main

    with pytest.raises(SystemExit):
        # missing -m → SystemExit, but argparse must accept --format jsonl
        main(["generate", "-p", "hi", "--format", "jsonl"])


def test_top_level_help_is_ascii():
    """Top-level `--help` must be pure ASCII so it never crashes on
    Windows cp1252 / POSIX C locale stdout. Subparser help strings live
    here too — keep them clean."""
    import argparse

    from turboquant.cli import main  # noqa: F401  (forces parser construction below)

    # Re-build the same parser to inspect formatted help text:
    sys.argv_backup = sys.argv
    try:
        # `main` builds + parses; we only need the formatted help string.
        # Use a separate run that captures `--help` via SystemExit.
        from io import StringIO

        buf = StringIO()
        old_stdout = sys.stdout
        sys.stdout = buf
        try:
            try:
                main(["--help"])
            except SystemExit:
                pass
        finally:
            sys.stdout = old_stdout
        text = buf.getvalue()
    finally:
        sys.argv = sys.argv_backup

    assert text, "--help produced no output"
    non_ascii = [(i, ch) for i, ch in enumerate(text) if ord(ch) > 127]
    assert not non_ascii, (
        f"top-level --help contains non-ASCII chars: {non_ascii[:5]} "
        f"(would crash Windows cp1252 stdout)"
    )
    # Sanity: argparse's `argparse` import is satisfied
    assert argparse


def test_top_level_help_includes_tips_epilog():
    """The 'Tips:' epilog at the bottom of `--help` is the most reliable
    spot to teach users about HF refs and config init."""
    from io import StringIO

    from turboquant.cli import main

    buf = StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        try:
            main(["--help"])
        except SystemExit:
            pass
    finally:
        sys.stdout = old_stdout
    text = buf.getvalue()
    assert "Tips:" in text
    assert "owner/repo:file.gguf" in text
    assert "doctor" in text


def test_ensure_utf8_stdio_is_idempotent():
    """`_ensure_utf8_stdio` must be a no-op safe-to-call-twice and must
    not raise when stdout doesn't support reconfigure (e.g. capsys)."""
    from turboquant.cli import _ensure_utf8_stdio

    _ensure_utf8_stdio()
    _ensure_utf8_stdio()  # second call must also succeed


# ---------------------------------------------------------------------------
# config.resolve_model HF reference parsing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "ref,expected",
    [
        # hf:// scheme
        (
            "hf://TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tinyllama-Q4_K_M.gguf",
            ("TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF", "tinyllama-Q4_K_M.gguf"),
        ),
        (
            "hf://owner/repo/sub/dir/m.gguf",
            ("owner/repo", "sub/dir/m.gguf"),
        ),
        # owner/repo:filename form
        (
            "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF:tinyllama-Q4_K_M.gguf",
            ("TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF", "tinyllama-Q4_K_M.gguf"),
        ),
        # local paths must NOT be parsed as HF refs
        ("./model.gguf", (None, None)),
        ("/abs/path/model.gguf", (None, None)),
        ("C:\\models\\m.gguf", (None, None)),  # Windows drive letter
        ("model.gguf", (None, None)),
        ("just/a/path.gguf", (None, None)),  # 2 slashes, no colon
        # malformed hf:// refs are ignored (caller's path-not-found will fire)
        ("hf://owner/repo", (None, None)),  # missing filename
        ("hf://justone", (None, None)),
        # owner/repo: with non-gguf filename = treat as local path
        ("owner/repo:something.txt", (None, None)),
    ],
)
def test_parse_hf_ref(ref, expected):
    from turboquant.config import _parse_hf_ref

    assert _parse_hf_ref(ref) == expected


def test_resolve_model_local_paths_passthrough():
    """resolve_model returns local paths untouched (no alias, no HF ref)."""
    from turboquant.config import resolve_model

    for s in ("./model.gguf", "/abs/m.gguf", "C:\\m.gguf", "plain.gguf"):
        assert resolve_model(s) == s


@pytest.mark.parametrize(
    "arg,expected",
    [
        ("./model", True),
        ("/abs/path", True),
        ("rel/path", True),
        ("C:\\m", True),
        ("~/m", True),
        ("chat", False),
        ("generate", False),
        ("rotate", False),
        ("-h", False),
        ("--block", False),
        ("model.gguf", False),
    ],
)
def test_main_module_path_heuristic(arg, expected):
    """`python -m turboquant <subcommand>` must NOT silently rewrite the
    subcommand to `rotate <subcommand>` (which broke `--help` for any
    subcommand added after v0.3)."""
    from turboquant.__main__ import _looks_like_path

    assert _looks_like_path(arg) is expected


def test_main_module_does_not_hijack_subcommand(monkeypatch):
    """End-to-end: `python -m turboquant chat --help` must reach the
    chat subparser, not get rewritten to `rotate chat --help`."""
    from turboquant import __main__ as m

    captured = []

    def fake_main(args):
        captured.append(list(args))
        return 0

    monkeypatch.setattr(m, "_main", fake_main)
    m.main(["chat", "--help"])
    assert captured == [["chat", "--help"]]
    captured.clear()
    m.main(["doctor"])
    assert captured == [["doctor"]]


def test_config_subcommands(tmp_path, monkeypatch, capsys):
    """`turbocpp config init / show / path / validate` round-trip."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    from turboquant.cli import main

    # path
    rc = main(["config", "path"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert "config.toml" in out

    # init (no file → wrote)
    rc = main(["config", "init"])
    assert rc == 0
    expected = tmp_path / "turbocpp" / "config.toml"
    assert expected.is_file()

    # init (no --force → refuse)
    rc = main(["config", "init"])
    assert rc == 2

    # init --force (overwrite)
    rc = main(["config", "init", "--force"])
    assert rc == 0

    # show
    rc = main(["config", "show"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[defaults]" in out and "[models]" in out

    # validate
    rc = main(["config", "validate"])
    assert rc == 0


def test_doctor_no_network_flag_parsed():
    """Argparse must accept `doctor --no-network` (offline-mode flag)."""
    from turboquant.cli import main

    rc = main(["doctor", "--no-network"])
    # rc is the number of FAILs; with --no-network the wheel-URL check
    # is skipped so it can't FAIL on network. Other checks (python, cpu)
    # are environment-dependent — just assert it ran without TypeError.
    assert isinstance(rc, int)


def test_download_accepts_hf_url_ref(monkeypatch, tmp_path):
    """`turbocpp download hf://owner/repo/file.gguf` (no FILENAME positional)
    splits into (owner/repo, file.gguf) before calling hf_hub_download."""
    import sys
    import types

    calls = {}

    def fake_dl(repo_id, filename, cache_dir, **kw):
        calls["repo_id"] = repo_id
        calls["filename"] = filename
        return str(tmp_path / "x.gguf")

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = fake_dl  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    from turboquant.cli import main

    rc = main(["download", "hf://owner/repo/file.gguf"])
    assert rc == 0
    assert calls["repo_id"] == "owner/repo"
    assert calls["filename"] == "file.gguf"


def test_download_accepts_combined_ref(monkeypatch, tmp_path):
    """`turbocpp download owner/repo:file.gguf` should split into two
    args before calling hf_hub_download."""
    import sys
    import types

    calls = {}

    def fake_dl(repo_id, filename, cache_dir, **kw):
        calls["repo_id"] = repo_id
        calls["filename"] = filename
        return str(tmp_path / "x.gguf")

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = fake_dl  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    from turboquant.cli import main

    rc = main(["download", "owner/repo:file.gguf"])
    assert rc == 0
    assert calls["repo_id"] == "owner/repo"
    assert calls["filename"] == "file.gguf"


def test_main_module_rotate_back_compat(monkeypatch):
    """The pre-0.3 form `python -m turboquant <model_dir> <out_dir>` is
    still rewritten to `rotate <model_dir> <out_dir>`."""
    from turboquant import __main__ as m

    captured = []
    monkeypatch.setattr(m, "_main", lambda args: captured.append(list(args)) or 0)
    m.main(["./Llama-3-8B", "./out-dir"])
    assert captured == [["rotate", "./Llama-3-8B", "./out-dir"]]


def test_resolve_model_hf_ref_calls_hf_hub_download(monkeypatch, tmp_path):
    """resolve_model('owner/repo:file.gguf') triggers hf_hub_download."""
    import sys
    import types

    calls = {}

    def fake_dl(repo_id, filename, cache_dir, **kw):
        calls["repo_id"] = repo_id
        calls["filename"] = filename
        calls["cache_dir"] = cache_dir
        return str(tmp_path / "fake.gguf")

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = fake_dl  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    from turboquant.config import resolve_model

    out = resolve_model("TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF:tinyllama-Q4_K_M.gguf")
    assert calls["repo_id"] == "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF"
    assert calls["filename"] == "tinyllama-Q4_K_M.gguf"
    assert "turbocpp/models" in calls["cache_dir"].replace("\\", "/")
    assert out == str(tmp_path / "fake.gguf")


# ---------------------------------------------------------------------------
# runtime commands against a stub llama_cpp
# ---------------------------------------------------------------------------
@pytest.fixture
def fake_llama(monkeypatch, tmp_path):
    """Install a stub `llama_cpp` module. Its Llama records the kwargs it was
    built with in `state["kwargs"]` and serves canned outputs from `state`.
    Yields (model_path, state)."""
    import types

    state: dict = {"kwargs": None}

    class FakeLlama:
        def __init__(self, **kw):
            state["kwargs"] = kw

        def __call__(self, prompt, stream=False, **kw):
            if stream:
                return iter(state["stream"])
            return state["completion"]

        def create_embedding(self, text):
            return {"data": [{"embedding": state["embedding"]}]}

        def create_chat_completion(self, messages, **kw):
            state.setdefault("chat_calls", []).append([dict(m) for m in messages])
            reply = state["replies"].pop(0)
            if isinstance(reply, Exception):
                raise reply
            return iter(
                [{"choices": [{"delta": {"role": "assistant"}}]}]
                + [{"choices": [{"delta": {"content": piece}}]} for piece in reply]
                + [{"choices": [{"delta": {}, "finish_reason": "stop"}]}]
            )

    mod = types.ModuleType("llama_cpp")
    mod.Llama = FakeLlama  # type: ignore[attr-defined]
    mod.LlamaGrammar = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llama_cpp", mod)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    model = tmp_path / "m.gguf"
    model.write_bytes(b"")
    return str(model), state


def _stream_chunk(text, finish=None):
    return {"choices": [{"text": text, "finish_reason": finish}]}


def test_generate_counts_tokens_not_the_finish_chunk(fake_llama, capsys):
    from turboquant.cli import main

    model, state = fake_llama
    state["stream"] = [_stream_chunk("Hello"), _stream_chunk(" world"), _stream_chunk("", "length")]
    assert main(["generate", "-m", model, "-p", "hi", "-n", "2"]) == 0
    out, err = capsys.readouterr()
    assert out.startswith("Hello world")
    assert "[2 tokens in" in err


def test_generate_logprobs_with_numpy_floats(fake_llama, capsys):
    np = pytest.importorskip("numpy")
    from turboquant.cli import main

    model, state = fake_llama
    state["completion"] = {
        "choices": [
            {
                "text": " Paris",
                "logprobs": {"top_logprobs": [{" Paris": np.float32(-0.25)}]},
            }
        ],
        "usage": {"completion_tokens": 1},
    }
    assert main(["generate", "-m", model, "-p", "hi", "--logprobs", "1"]) == 0
    err = capsys.readouterr().err
    assert '" Paris": -0.25' in err
    assert state["kwargs"]["logits_all"] is True


def test_embed_mean_pools_per_token_embeddings(fake_llama, capsys):
    import json

    from turboquant.cli import main

    model, state = fake_llama
    state["embedding"] = [[1.0, 2.0], [3.0, 6.0]]  # one vector per token
    assert main(["embed", "-m", model, "--text", "hi", "--format", "jsonl"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["embedding"] == [2.0, 4.0]
    assert "mean-pooling" in err

    state["embedding"] = [3.0, 4.0]  # already pooled
    assert main(["embed", "-m", model, "--text", "hi", "--format", "jsonl", "--normalize"]) == 0
    assert json.loads(capsys.readouterr().out)["embedding"] == [0.6, 0.8]


def test_perf_flags_reach_llama(fake_llama, capsys):
    from turboquant.cli import main

    model, state = fake_llama
    state["stream"] = [_stream_chunk("x")]
    argv = ["generate", "-m", model, "-p", "hi", "--n-batch", "64", "--cache-type-v", "q8_0"]
    assert main(argv) == 0
    kw = state["kwargs"]
    assert kw["n_batch"] == 64
    assert kw["type_v"] == 8  # GGML_TYPE_Q8_0
    # llama.cpp only supports a quantized V cache with flash attention on.
    assert kw["flash_attn"] is True
    assert "flash attention" in capsys.readouterr().err

    assert main(["generate", "-m", model, "-p", "hi", "--cache-type-k", "q4_0"]) == 0
    assert state["kwargs"]["type_k"] == 2 and "flash_attn" not in state["kwargs"]


def test_serve_leaves_threads_to_llama_cpp_by_default(fake_llama, monkeypatch):
    """ModelSettings rejects n_threads=0, which `serve` used to pass when
    --threads wasn't given."""
    import types

    model, _ = fake_llama
    seen: dict = {}

    def settings_cls(name):
        def init(self, **kw):
            seen[name] = kw

        return type(name, (), {"__init__": init})

    settings = types.ModuleType("llama_cpp.server.settings")
    settings.ModelSettings = settings_cls("ModelSettings")  # type: ignore[attr-defined]
    settings.ServerSettings = settings_cls("ServerSettings")  # type: ignore[attr-defined]
    app = types.ModuleType("llama_cpp.server.app")
    app.create_app = lambda **kw: "app"  # type: ignore[attr-defined]
    uvicorn = types.ModuleType("uvicorn")
    uvicorn.run = lambda app, **kw: seen.setdefault("run", kw)  # type: ignore[attr-defined]
    for name, m in (
        ("llama_cpp.server", types.ModuleType("llama_cpp.server")),
        ("llama_cpp.server.settings", settings),
        ("llama_cpp.server.app", app),
        ("uvicorn", uvicorn),
    ):
        monkeypatch.setitem(sys.modules, name, m)

    from turboquant.cli import main

    assert main(["serve", "-m", model, "-q", "--flash-attn"]) == 0
    assert "n_threads" not in seen["ModelSettings"]
    assert seen["ModelSettings"]["flash_attn"] is True

    assert main(["serve", "-m", model, "-q", "--threads", "3"]) == 0
    assert seen["ModelSettings"]["n_threads"] == 3


def test_chat_repl_commands_and_recovery(fake_llama, monkeypatch, capsys, tmp_path):
    import json

    from turboquant.cli import main

    model, state = fake_llama
    hist = tmp_path / "h.json"
    state["replies"] = [
        ValueError("Requested tokens (9000) exceed context window of 4096"),
        ["Hi", "!"],
    ]
    lines = iter(["/save", "/load", "/frobnicate", "/etc/hosts?", "hello", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))

    assert main(["chat", "-m", model, "--history", str(hist), "--no-resume"]) == 0
    err = capsys.readouterr().err
    assert "(usage: /save PATH)" in err and "(usage: /load PATH)" in err
    assert "unknown command /frobnicate" in err
    assert "exceed context window" in err and "--ctx" in err
    # A path-like message isn't a command; it failed (context error), so
    # the next turn must not carry it along.
    assert state["chat_calls"][0][-1] == {"role": "user", "content": "/etc/hosts?"}
    assert state["chat_calls"][1] == [{"role": "user", "content": "hello"}]
    assert json.loads(hist.read_text()) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Hi!"},
    ]
    assert list(tmp_path.glob(".h.json*")) == []  # atomic write left no temp file


def test_chat_ignores_malformed_history(fake_llama, monkeypatch, capsys, tmp_path):
    from turboquant.cli import main

    model, state = fake_llama
    hist = tmp_path / "h.json"
    hist.write_text('{"role": "user"}')  # not a list
    monkeypatch.setattr("builtins.input", lambda prompt="": "/quit")
    assert main(["chat", "-m", model, "--history", str(hist)]) == 0
    assert "ignoring unreadable history" in capsys.readouterr().err
    assert hist.read_text().strip() == "[]"


def test_rm_model_deletes_hf_cache_blobs(tmp_path, monkeypatch, capsys):
    """Downloads land in huggingface_hub's layout (snapshot symlink ->
    blob); deleting only the symlink freed nothing."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    repo = tmp_path / "turbocpp" / "models" / "models--o--r"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "aaa").write_bytes(b"x" * 1000)
    (repo / "blobs" / "bbb").write_bytes(b"y" * 500)
    for rev, name, blob in (
        ("r1", "a.gguf", "aaa"),
        ("r1", "b.gguf", "bbb"),
        ("r2", "b2.gguf", "bbb"),
    ):
        (repo / "snapshots" / rev).mkdir(parents=True, exist_ok=True)
        # Native separators, as huggingface_hub writes them: Windows can't
        # follow a relative link whose target is written with "/".
        try:
            (repo / "snapshots" / rev / name).symlink_to(os.path.join("..", "..", "blobs", blob))
        except OSError:  # Windows without developer mode
            pytest.skip("can't create symlinks here (huggingface_hub copies files instead)")

    from turboquant.cli import main

    assert main(["rm-model", "a.gguf", "b.gguf"]) == 0
    assert not (repo / "blobs" / "aaa").exists()  # unreferenced now: deleted
    assert (repo / "blobs" / "bbb").exists()  # r2/b2.gguf still links to it
    assert (repo / "snapshots" / "r2" / "b2.gguf").read_bytes() == b"y" * 500
    assert "freed 0.00 GB" in capsys.readouterr().err

    assert main(["rm-model", "--all"]) == 0
    assert not (repo / "blobs" / "bbb").exists()


def test_config_validate_reports_bad_toml(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "turbocpp").mkdir()
    (tmp_path / "turbocpp" / "config.toml").write_text("[defaults\nthreads = 4\n")
    from turboquant.cli import main

    assert main(["config", "validate"]) == 1
    assert "config.toml" in capsys.readouterr().err


def test_download_failure_is_a_friendly_error(monkeypatch, tmp_path, capsys):
    import types

    def fake_dl(**kw):
        raise OSError("404 Client Error: Entry Not Found for url: https://huggingface.co/x")

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = fake_dl  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    from turboquant.cli import main

    assert main(["download", "o/r", "nope.gguf"]) == 1
    err = capsys.readouterr().err
    assert "couldn't download o/r/nope.gguf" in err and "Entry Not Found" in err


def test_pick_wheel_warns_on_unknown_cpu_tier(capsys, clean_wheel_env):
    from turboquant.cli import main

    args = ["pick-wheel", "--platform", "linux-x86_64", "--variant"]
    assert main([*args, "basic_avx512_fma_f16c_vnni"]) == 0  # not a published tier
    assert "isn't a CPU tier pick-wheel knows" in capsys.readouterr().err
    assert main([*args, "basic_avx512_fma_f16c_vnni_vbmi"]) == 0
    assert "isn't a CPU tier" not in capsys.readouterr().err
