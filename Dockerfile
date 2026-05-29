# syntax=docker/dockerfile:1

# Minimal image to run the FastAPI app and serve static files.
# Connects to external inference backends via env vars (vLLM/llama.cpp).

ARG PYTHON_VERSION=3.10
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000

WORKDIR /app

# System deps kept minimal; add build tools only if needed by your wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
  && rm -rf /var/lib/apt/lists/*

# Copy only what the runtime needs: source and static assets.
COPY src/ /app/src/
COPY static/ /app/static/

# Install minimal runtime dependencies for the API (backends run externally).
RUN pip install --no-cache-dir \
    fastapi>=0.110 \
    uvicorn[standard]>=0.23 \
    httpx>=0.24 \
    pydantic>=2 \
    python-dotenv>=1.0

# Make source importable without installing the package.
ENV PYTHONPATH=/app/src

EXPOSE 8000

# Start the API. Backend selection and endpoints are controlled via env vars.
CMD ["sh", "-c", "uvicorn llm_ft.api:app --host ${API_HOST:-0.0.0.0} --port ${API_PORT:-8000}"]

