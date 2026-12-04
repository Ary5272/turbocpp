# syntax=docker/dockerfile:1.7
#
# turbocpp Docker image — same workflow accessibility as llama.cpp,
# but llama-cpp-python is installed from a PREBUILT WHEEL hosted at
# https://huggingface.co/datasets/AIencoder/llama-cpp-wheels.
#
# No C++ compile step → image build is ~30 seconds instead of ~10 minutes,
# and the image works on any x86_64 host with AVX2 + FMA + F16C
# (effectively every cloud / CI / consumer CPU made after 2013).
# For another CPU tier or a GPU build, override the wheel:
#   docker build --target cpu \
#     --build-arg LLAMA_CPP_WHEEL_URL="$(turbocpp pick-wheel --platform linux-x86_64 --gpu cuda12)" .
#
# Targets:
#   :cpu        full turbocpp toolchain — `turbocpp generate|serve|rotate|bench`,
#               plus `convert_hf_to_gguf.py` from llama.cpp's Python utils.
#   :server     inherits cpu; CMD launches the OpenAI-compatible HTTP server
#               on :8080 (via llama-cpp-python's built-in FastAPI app).
#   :turboquant inherits cpu; adds torch + transformers so `turbocpp rotate`
#               actually runs on a HuggingFace model checkpoint.
#
# Build:
#   docker build --target cpu        -t turbocpp:cpu        .
#   docker build --target server     -t turbocpp:server     .
#   docker build --target turboquant -t turbocpp:turboquant .
#
# Run examples:
#   # one-shot inference
#   docker run --rm -v ~/models:/models turbocpp:cpu \
#          generate -m /models/m.gguf -p "Hello" -n 64
#
#   # OpenAI-compat server
#   docker run --rm -p 8080:8080 -v ~/models:/models turbocpp:server \
#          -m /models/m.gguf
#
#   # offline rotation pipeline
#   docker run --rm -v ~/models:/models turbocpp:turboquant \
#          rotate /models/Llama-3-8B /models/Llama-3-8B-tq

ARG PY=3.12

# ============================================================================
# Stage: base — Python + a couple of small native deps llama-cpp-python needs
# ============================================================================
FROM python:${PY}-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        libopenblas0 \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --upgrade pip

# ============================================================================
# Stage: cpu — turbocpp + llama-cpp-python via prebuilt wheels
# ============================================================================
FROM base AS cpu

# llama-cpp-python has no prebuilt wheels on PyPI (only an sdist that
# compiles llama.cpp), so take one from the HF wheel mirror. Since 0.3.20
# the wheels are py3-none, so this URL works for any PY build arg. The
# default is what `turbocpp pick-wheel --platform linux-x86_64` prints.
ARG LLAMA_CPP_WHEEL_URL=https://huggingface.co/datasets/AIencoder/llama-cpp-wheels/resolve/main/linux/x86_64/cpu-avx2-fma-f16c/0.3.36/llama_cpp_python-0.3.36%2Bbasic_avx2_fma_f16c-py3-none-manylinux_2_31_x86_64.whl
# turbocpp itself comes from this checkout, so the image matches the source
# tree it was built from. Set TURBOCPP_PKG=turbocpp==X.Y.Z to use PyPI.
ARG TURBOCPP_PKG=/src/turbocpp

COPY pyproject.toml README.md LICENSE /src/turbocpp/
COPY turboquant /src/turbocpp/turboquant
RUN pip install --only-binary=:all: \
        "${LLAMA_CPP_WHEEL_URL}" \
        "gguf>=0.10" \
 && pip install "${TURBOCPP_PKG}"

# Sanity check: the unified CLI is reachable AND every subcommand parses
# (catches help-string crashes early). Also asserts llama-cpp-python and
# huggingface_hub actually loaded.
RUN turbocpp --help >/dev/null \
 && turbocpp doctor --no-network 2>&1 | tee /tmp/doctor.log \
 && python -c "import llama_cpp, huggingface_hub; print('lcpp', llama_cpp.__version__, 'hub', huggingface_hub.__version__)"

WORKDIR /work
ENTRYPOINT ["turbocpp"]
CMD ["--help"]

# ============================================================================
# Stage: server — OpenAI-compatible HTTP API on :8080
# ============================================================================
FROM cpu AS server

# llama-cpp-python's built-in server uses FastAPI + Uvicorn.
RUN pip install \
        "uvicorn[standard]>=0.30" \
        "fastapi>=0.110" \
        "sse-starlette>=1.8" \
        "starlette-context>=0.3.6" \
        "pydantic-settings>=2.0"

EXPOSE 8080
ENTRYPOINT ["turbocpp", "serve", "--host", "0.0.0.0", "--port", "8080"]
CMD []

# ============================================================================
# Stage: turboquant — adds the offline rotation pipeline (torch+transformers)
# ============================================================================
FROM cpu AS turboquant

# Torch + transformers + co. --only-binary=:all: forces every package to
# come from a wheel; combined with the cpu stage's llama-cpp-python pin
# this prevents pip's resolver from upgrading + source-rebuilding it.
# Use the official PyTorch CPU index so the torch wheel is the slim
# (~200 MB) CPU build, not the 2 GB CUDA one.
RUN pip install --only-binary=:all: \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.0" \
        "transformers>=4.40" \
        "safetensors>=0.4" \
        "numpy>=1.24"

ENTRYPOINT ["turbocpp"]
CMD ["rotate", "--help"]
