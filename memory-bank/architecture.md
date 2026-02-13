# Architecture and File Roles

This repository hosts a minimal, robust web interface for interacting with a fine‑tuned Llama 3 model. Below maps each file/directory to its purpose based on the current design and plan.

## Root Files
- `.gitignore`: Protects repository hygiene; ignores caches, venvs, build artifacts, OS/editor files, local `data/`, and `.env*` secrets.
- `AGENTS.md`: Contributor guide with structure, style, testing, and PR rules leveraged by human/agent contributors.
- `design-document.md`: System goals, architecture overview, data flow, interfaces, configuration, and security baseline.
- `tech-stack.md`: Simplest robust stack: vLLM (GPU) and llama.cpp (CPU) backends, FastAPI API, static HTML front end.
- `implementation-plan.md`: Initial implementation plan snapshot. The living, updated plan is `memory-bank/implementation-plan.md`.

## Memory Bank
- `memory-bank/implementation-plan.md`: Canonical step-by-step plan; updated as decisions are made (SSE w/ OpenAI format, fetch streaming, no auth/CORS; dual backends).
- `memory-bank/design-document.md`: Copy of the design used as a reference for implementation details.
- `memory-bank/tech-stack.md`: Copy of the stack rationale with operational notes.
- `memory-bank/progress.md`: Chronological log of concrete actions taken for future developers.
- `memory-bank/architecture.md`: This document. Explains roles and directory contracts and records architectural insights as the repo evolves.

## Directories (Contracts)
- `src/`: Application source code. Expected contents later: FastAPI app entrypoint, routers (`/api/health`, `/api/chat`), backend adapters (vLLM, llama.cpp), logging/config utilities.
- `static/`: Front-end static assets. Minimal chat page using `fetch` + SSE (OpenAI-style event lines) for streaming.
- `configs/`: Configuration artifacts (e.g., `.env.example`, optional YAML). No secrets; environment variables drive runtime.
- `scripts/`: Operational helpers (e.g., `dev.sh`, QLoRA merge to HF safetensors, HF→GGUF conversion for llama.cpp, compose helpers).
- `tests/`: Pytest tests mirroring `src/` (health check, SSE connectivity, error paths). Filenames follow `test_*.py`.
- `data/`: Local-only datasets or transient artifacts; git-ignored. Do not commit private/large files.

## Ports and Interfaces (Planned)
- API: `:8000` (FastAPI). Endpoints: `GET /api/health`, `POST /api/chat` (SSE, OpenAI event format, no auth, no CORS).
- vLLM: `:8001` (OpenAI-compatible server) loading merged HF safetensors.
- llama.cpp: `:8002` (server) loading GGUF quantized model.
