# Build from the repo root: docker build -f infra/Dockerfile .
FROM node:24.24.0-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:3.12.16-slim
# git holds the live record: the job commits to it and the service checks commit times.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PATH=/app/.venv/bin:$PATH
WORKDIR /app
COPY pyproject.toml uv.lock ./
# No PyTorch: nothing served needs it, and it is by far the biggest package.
RUN uv sync --locked --no-default-groups --group api --no-install-project --no-cache
COPY src/ src/
COPY api/ api/
RUN uv sync --locked --no-default-groups --group api --no-cache
COPY --from=web /web/dist web/dist
RUN useradd --uid 10001 --create-home app && install -d -o app /record
USER app
ENV CLOCKBREAK_RECORD_DIR=/record PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "api.app:from_env", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
