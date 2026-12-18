FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS base
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    FASTEMBED_CACHE_PATH=/models \
    PATH="/app/.venv/bin:$PATH"

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Bake the embedding model into the image: the container starts fast and works offline.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

COPY src ./src
RUN uv sync --frozen --no-dev

COPY docs ./docs
COPY evals ./evals
ENV DOCS_DIR=/app/docs \
    INDEX_PATH=/data/index.sqlite


FROM base AS test
RUN uv sync --frozen
COPY tests ./tests
CMD ["pytest", "-q"]


FROM base AS app
EXPOSE 8000
CMD ["docs-assistant", "serve", "--host", "0.0.0.0", "--port", "8000"]
