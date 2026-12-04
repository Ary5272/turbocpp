"""Pick the best prebuilt llama-cpp-python wheel for this host.

PyPI only ships llama-cpp-python as an sdist, so a plain `pip install`
compiles llama.cpp from source. Prebuilt wheels live on the Hugging Face
Hub in the AIencoder/llama-cpp-wheels dataset (point TURBOCPP_WHEEL_REPO
at another dataset with the same layout to use a mirror), laid out as

    {os}/{arch}/{build}/{version}/llama_cpp_python-{version}[+{tag}]-{pytag}-{platform}.whl

for example

    linux/x86_64/cpu-avx2-fma-f16c/0.3.36/
        llama_cpp_python-0.3.36+basic_avx2_fma_f16c-py3-none-manylinux_2_31_x86_64.whl

On Linux x86_64 there is one build per CPU-feature tier. We read the
host's CPU flags and pick the most aggressive tier the CPU supports, the
same idea as `-march=native` but at install time. Every other platform
gets a single build (Metal on Apple Silicon).

Linux x86_64 CPU tiers, most to least aggressive:

    basic_avx512_fma_f16c_vnni_vbmi_bf16_amx   Sapphire Rapids and newer
    basic_avx512_fma_f16c_vnni_vbmi            Ice Lake, Zen 4
    basic_avx512_fma_f16c                      Skylake-X, Cascade Lake
    basic_avx2_fma_f16c_avxvnni                Alder Lake and newer client chips
    basic_avx2_fma_f16c                        Haswell / Zen 1 and newer
    basic_avx_f16c                             Ivy Bridge
    basic_avx                                  Sandy Bridge
    basic                                      any x86-64

Usage:
    from turboquant.cpu_features import best_wheel_url
    url = best_wheel_url()           # auto for current host
"""

from __future__ import annotations

import os
import platform
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

# Newest release the mirror publishes for every supported platform. From
# 0.3.20 on, wheels are tagged py3-none, so one wheel covers every CPython 3.
LLAMA_CPP_VERSION = "0.3.36"
DEFAULT_WHEEL_REPO = "AIencoder/llama-cpp-wheels"


class NoWheelError(ValueError):
    """No prebuilt wheel exists for the requested platform/backend."""


# platform key -> (os folder, arch folder, wheel platform tag)
PLATFORMS: dict[str, tuple[str, str, str]] = {
    "linux-x86_64": ("linux", "x86_64", "manylinux_2_31_x86_64"),
    "linux-aarch64": ("linux", "aarch64", "manylinux2014_aarch64.manylinux_2_17_aarch64"),
    "windows-x86_64": ("windows", "x86_64", "win_amd64"),
    "macos-arm64": ("macos", "arm64", "macosx_11_0_arm64"),
}

# Variant used when there's nothing to probe: a foreign --platform, or a
# Linux host whose CPU flags can't be read.
DEFAULT_VARIANTS: dict[str, str] = {
    "linux-x86_64": "basic_avx2_fma_f16c",
    "linux-aarch64": "cpu",
    "windows-x86_64": "cpu",
    "macos-arm64": "metal",
}

# What llama.cpp's GGML_AVX512 build option compiles for (x86-64-v4).
_AVX512 = frozenset({"avx512f", "avx512cd", "avx512vl", "avx512dq", "avx512bw"})

# Linux x86_64 CPU tiers, most aggressive first. Flag names are normalized
# (lowercase, no "_" / "-" / "."), so /proc/cpuinfo's `avx512_vnni` and
# py-cpuinfo's `avx512vnni` both match.
CPU_TIERS: tuple[tuple[str, frozenset[str]], ...] = (
    (
        "basic_avx512_fma_f16c_vnni_vbmi_bf16_amx",
        _AVX512
        | {
            "fma",
            "f16c",
            "avx512vnni",
            "avx512vbmi",
            "avx512bf16",
            "amxtile",
            "amxint8",
            "amxbf16",
        },
    ),
    ("basic_avx512_fma_f16c_vnni_vbmi", _AVX512 | {"fma", "f16c", "avx512vnni", "avx512vbmi"}),
    ("basic_avx512_fma_f16c", _AVX512 | {"fma", "f16c"}),
    ("basic_avx2_fma_f16c_avxvnni", frozenset({"avx", "avx2", "fma", "f16c", "avxvnni"})),
    ("basic_avx2_fma_f16c", frozenset({"avx", "avx2", "fma", "f16c"})),
    ("basic_avx_f16c", frozenset({"avx", "f16c"})),
    ("basic_avx", frozenset({"avx"})),
    ("basic", frozenset()),
)
CPU_TIER_NAMES = tuple(name for name, _ in CPU_TIERS)

# GPU backends per platform. CUDA builds on Linux also come in CPU tiers.
GPU_BACKENDS: dict[str, tuple[str, ...]] = {
    "linux-x86_64": ("cuda12.4", "cuda12.6", "cuda12.8", "cuda12.9", "vulkan", "opencl", "sycl"),
    "windows-x86_64": ("cuda12.4", "cuda12.6", "cuda12.8"),
    "macos-arm64": ("metal",),
}
# `cuda12` predates the per-minor-version builds; 12.4 runs on the widest
# range of drivers. Use cuda12.8+ for Blackwell (RTX 50xx) GPUs.
GPU_ALIASES = {"cuda12": "cuda12.4", "cuda": "cuda12.4"}
GPU_VARIANTS: tuple[str, ...] = tuple(
    dict.fromkeys([*GPU_ALIASES, *(b for bs in GPU_BACKENDS.values() for b in bs)])
)
_CUDA_CPU_TIERS = ("avx512_fma_f16c", "avx2_fma_f16c", "basic")


def _norm_flag(flag: str) -> str:
    return re.sub(r"[_.\-]", "", flag.lower())


def _cpu_flags() -> set[str]:
    """Best-effort CPU feature detection. Returns raw (unnormalized) names."""
    flags: set[str] = set()

    # Linux: /proc/cpuinfo is the canonical source.
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("flags") or line.startswith("Features"):
                        flags.update(line.split(":", 1)[1].split())
                        break
        except OSError:
            pass

    # Anywhere else (or a locked-down /proc): py-cpuinfo, if installed.
    if not flags:
        try:
            import cpuinfo  # type: ignore

            flags.update(cpuinfo.get_cpu_info().get("flags", []))
        except Exception:
            pass

    return flags


def host_platform() -> str:
    """Platform key for this interpreter, e.g. 'linux-x86_64' or 'macos-arm64'."""
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    if sys.platform.startswith("linux"):
        return f"linux-{arch}"
    if sys.platform == "darwin":
        return "macos-arm64" if arch == "aarch64" else f"macos-{arch}"
    if sys.platform in ("win32", "cygwin"):
        return f"windows-{arch}"
    return f"{sys.platform}-{arch}"


def detect_cpu_tier(flags: set[str] | None = None) -> str:
    """Most aggressive Linux x86_64 CPU tier the given (or host) flags support."""
    raw = _cpu_flags() if flags is None else flags
    if not raw:
        # Unreadable flags: assume a post-2013 CPU rather than the slowest build.
        return DEFAULT_VARIANTS["linux-x86_64"]
    have = {_norm_flag(f) for f in raw}
    for name, required in CPU_TIERS:
        if required <= have:
            return name
    return "basic"


def detect_variant() -> str:
    """Return the wheel variant tag that best fits this host.

    On Linux x86_64 that's a CPU tier (see CPU_TIERS). Apple Silicon gets
    'metal'; other platforms have a single generic build, 'cpu'."""
    plat = host_platform()
    if plat == "linux-x86_64":
        return detect_cpu_tier()
    return DEFAULT_VARIANTS.get(plat, "cpu")


def _version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for p in version.split("+", 1)[0].split("."):
        m = re.match(r"\d+", p)
        parts.append(int(m.group()) if m else 0)
    return tuple(parts)


def _py_tag(version: str, py_version: str | None) -> str:
    if _version_tuple(version) >= (0, 3, 20):
        return "py3-none"
    py = (py_version or f"{sys.version_info.major}{sys.version_info.minor}").replace(".", "")
    return f"cp{py}-cp{py}"


def _build_dir_and_tag(plat: str, variant: str) -> tuple[str, str | None]:
    """Map a variant tag to (build folder, local-version tag) for `plat`."""
    if plat == "linux-x86_64":
        if variant == "basic":
            return "cpu", "basic"
        if variant.startswith("basic_"):
            return "cpu-" + variant[len("basic_") :].replace("_", "-"), variant
        m = re.fullmatch(r"cu(\d\d)(\d)_[a-z0-9_]+", variant)
        if m:
            return f"cuda{m[1]}.{m[2]}", variant
        if variant.startswith(("openblas_", "mkl_")):
            return variant.replace("_", "-"), variant
        if variant in ("vulkan", "opencl", "sycl", "clblast", "rpc"):
            return variant, variant
    elif plat == "windows-x86_64":
        if variant == "cpu":
            return "cpu", None
        m = re.fullmatch(r"cu(\d\d)(\d)", variant)
        if m:
            return f"cuda{m[1]}.{m[2]}", variant
    elif plat == "linux-aarch64" and variant == "cpu":
        return "cpu", None
    elif plat == "macos-arm64" and variant == "metal":
        return "metal", None
    raise ValueError(f"unknown wheel variant {variant!r} for {plat}")


def _check_platform(plat: str | None) -> str:
    plat = plat or host_platform()
    if plat not in PLATFORMS:
        raise NoWheelError(
            f"no prebuilt llama-cpp-python wheels for {plat} "
            f"(available: {', '.join(PLATFORMS)}). "
            "`pip install llama-cpp-python` builds it from source instead."
        )
    return plat


def wheel_url(
    variant: str,
    *,
    version: str = LLAMA_CPP_VERSION,
    py_version: str | None = None,
    plat: str | None = None,
) -> str:
    """Compose the mirror URL for one wheel. Doesn't check that it exists;
    use url_exists() for that."""
    plat = _check_platform(plat)
    os_dir, arch_dir, plat_tag = PLATFORMS[plat]
    build, tag = _build_dir_and_tag(plat, variant)
    local = f"+{tag}" if tag else ""
    filename = f"llama_cpp_python-{version}{local}-{_py_tag(version, py_version)}-{plat_tag}.whl"
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    repo = os.environ.get("TURBOCPP_WHEEL_REPO", DEFAULT_WHEEL_REPO).strip("/")
    path = f"{os_dir}/{arch_dir}/{build}/{version}/{urllib.parse.quote(filename)}"
    return f"{endpoint}/datasets/{repo}/resolve/main/{path}"


def _default_variant(plat: str) -> str:
    return detect_variant() if plat == host_platform() else DEFAULT_VARIANTS[plat]


def best_wheel_url(
    variant: str | None = None,
    py_version: str | None = None,
    version: str = LLAMA_CPP_VERSION,
    plat: str | None = None,
) -> str:
    """URL of the prebuilt llama-cpp-python wheel that fits this host (or
    `plat`, e.g. 'linux-x86_64' when building a Docker image on a Mac).
    Override `variant` to force a tag. `py_version` ('312' or '3.12') only
    matters for versions before 0.3.20, which were built per CPython."""
    plat = _check_platform(plat)
    return wheel_url(
        variant or _default_variant(plat), version=version, py_version=py_version, plat=plat
    )


def gpu_wheel_url(
    backend: str,
    version: str = LLAMA_CPP_VERSION,
    py_version: str | None = None,
    plat: str | None = None,
) -> str:
    """URL for a GPU build. backend is one of GPU_VARIANTS; what's actually
    published depends on the platform (see GPU_BACKENDS)."""
    if backend not in GPU_VARIANTS:
        raise ValueError(f"unknown GPU backend {backend!r}; choose from {', '.join(GPU_VARIANTS)}")
    backend = GPU_ALIASES.get(backend, backend)
    plat = _check_platform(plat)
    if backend not in GPU_BACKENDS.get(plat, ()):
        avail = ", ".join(GPU_BACKENDS.get(plat, ())) or "none"
        raise NoWheelError(f"no {backend} wheels for {plat} (GPU builds there: {avail})")
    return wheel_url(_gpu_variant(backend, plat), version=version, py_version=py_version, plat=plat)


def _gpu_variant(backend: str, plat: str, cpu_tier: str | None = None) -> str:
    if not backend.startswith("cuda"):
        return backend  # vulkan / opencl / sycl / metal
    cu = "cu" + backend[len("cuda") :].replace(".", "")
    if plat != "linux-x86_64":
        return cu
    return f"{cu}_{cpu_tier or _cuda_cpu_tier(plat)}"


def _cuda_cpu_tier(plat: str) -> str:
    """Linux CUDA builds come in three CPU flavours; pick the best fit."""
    tier = _default_variant(plat)
    if tier.startswith("basic_avx512"):
        return "avx512_fma_f16c"
    if tier.startswith("basic_avx2_fma_f16c"):
        return "avx2_fma_f16c"
    return "basic"


def candidate_urls(
    variant: str | None = None,
    py_version: str | None = None,
    version: str = LLAMA_CPP_VERSION,
    plat: str | None = None,
    gpu: str | None = None,
) -> list[str]:
    """The best wheel first, then progressively more conservative builds
    of the same kind - handy for retry-until-one-installs loops."""
    plat = _check_platform(plat)
    if gpu:
        url = gpu_wheel_url(gpu, version=version, py_version=py_version, plat=plat)
        backend = GPU_ALIASES.get(gpu, gpu)
        if plat != "linux-x86_64" or not backend.startswith("cuda"):
            return [url]
        tiers = _CUDA_CPU_TIERS[_CUDA_CPU_TIERS.index(_cuda_cpu_tier(plat)) :]
        return [
            wheel_url(
                _gpu_variant(backend, plat, t), version=version, py_version=py_version, plat=plat
            )
            for t in tiers
        ]
    chosen = variant or _default_variant(plat)
    if plat != "linux-x86_64" or chosen not in CPU_TIER_NAMES:
        return [wheel_url(chosen, version=version, py_version=py_version, plat=plat)]
    ladder = CPU_TIER_NAMES[CPU_TIER_NAMES.index(chosen) :]
    return [wheel_url(v, version=version, py_version=py_version, plat=plat) for v in ladder]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # surface the 3xx instead of following it to the CDN


def url_exists(url: str, timeout: float = 10.0) -> bool | None:
    """HEAD `url` without following redirects. True if it exists (2xx, or
    the Hub's 3xx hand-off to its CDN), False on 404/410, None if we
    couldn't tell (offline, proxy trouble, 5xx)."""
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(urllib.request.Request(url, method="HEAD"), timeout=timeout):
            return True
    except urllib.error.HTTPError as e:
        if 300 <= e.code < 400:
            return True
        if e.code in (404, 410):
            return False
        return None
    except (urllib.error.URLError, OSError, ValueError):
        return None


if __name__ == "__main__":
    print("platform:   ", host_platform())
    print("variant:    ", detect_variant())
    try:
        print("wheel url:  ", best_wheel_url())
        print("\nfallback ladder:")
        for u in candidate_urls():
            print(" ", u)
    except NoWheelError as e:
        print("no wheel:   ", e)
