# poly-qwen-chat: web UI, API and the llama.cpp model server on an NVIDIA GPU.
#
# Built on llama.cpp's own "full" CUDA image: llama-server, ffmpeg (video), and the tools that convert
# safetensors models. The host only needs the NVIDIA driver (570 or newer) and the NVIDIA Container
# Toolkit. Models are not baked in: they download on first use into /data/cache (mount a volume there).
#
#   docker build -t poly-qwen-chat .
#   docker run --gpus all -p 8000:8000 -v chat-cache:/data/cache -v chat-data:/data/chats poly-qwen-chat

# b13435 is the first build with --moe-cache-fit, which the app relies on. Newer builds are listed at
# https://github.com/ggml-org/llama.cpp/pkgs/container/llama.cpp
ARG LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp:full-cuda-b13449

# ---------------------------------------------------------------------------- build
FROM ${LLAMA_IMAGE} AS build

COPY --from=ghcr.io/astral-sh/uv:0.8.4 /uv /usr/local/bin/uv

# Into a virtual environment of its own, away from the packages the converter uses.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON=/usr/bin/python3 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON_PREFERENCE=only-system \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

WORKDIR /src
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# ---------------------------------------------------------------------------- runtime
FROM ${LLAMA_IMAGE}

# Ubuntu's image comes with a user "ubuntu" that has uid 1000.
RUN (userdel --remove ubuntu 2>/dev/null || true) \
    && useradd --create-home --uid 1000 app \
    && mkdir -p /data/cache /data/chats /models \
    && chown -R app:app /data

COPY --from=build /opt/venv /opt/venv

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    POLY_CHAT_ENGINE=llama \
    POLY_CHAT_LLAMA_DIR=/app \
    POLY_CHAT_PYTHON=/usr/bin/python3 \
    POLY_CHAT_DATA_DIR=/data/chats \
    POLY_CHAT_CACHE_DIR=/data/cache \
    POLY_CHAT_MODELS_DIR=/models \
    POLY_CHAT_SERVE_ARGS=""

USER app
WORKDIR /data
VOLUME ["/data/cache", "/data/chats"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

# Extra `serve` flags (e.g. "--preload") go in POLY_CHAT_SERVE_ARGS; everything else is a
# POLY_CHAT_* variable (see README.md).
ENTRYPOINT []
CMD ["sh", "-c", "exec poly-chat serve --host 0.0.0.0 --port 8000 $POLY_CHAT_SERVE_ARGS"]
