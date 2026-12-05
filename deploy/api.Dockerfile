# FastAPI backend, CPU-only. Embeddings are an API call; the reranker runs locally and is baked in.
# Build context: repo root (see deploy/docker-compose.yml); ignores: api.Dockerfile.dockerignore.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /usr/local/bin/uv

WORKDIR /srv
COPY requirements.lock .
# The lock is resolved on a CUDA machine: drop the GPU wheels and take torch from the CPU index (~5 GB smaller).
RUN grep -vE '^(nvidia-|triton|cuda-)' requirements.lock > /tmp/requirements.cpu.txt \
 && uv pip install --system --no-cache --torch-backend=cpu -r /tmp/requirements.cpu.txt \
 && rm /tmp/requirements.cpu.txt

RUN useradd --create-home --uid 1000 app && mkdir /models /srv/logs && chown app /models /srv/logs
USER app
ENV HF_HOME=/models PYTHONUNBUFFERED=1
COPY --chown=app app ./app
# Bake the reranker into the image so start-up never downloads it. Must match RERANK_MODEL in .env.
ARG RERANK_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
ENV RERANK_MODEL=${RERANK_MODEL}
RUN python -c "from app.tools.reranker import get_reranker; get_reranker()"
# Never call the Hub at start-up (a RERANK_MODEL that is not baked in fails loudly).
ENV HF_HUB_OFFLINE=1
COPY --chown=app scripts ./scripts
COPY --chown=app sql ./sql

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
# One worker: the rate limiter and the reranker live in this process's memory (app/security.py).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
