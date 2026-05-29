# llm-ft — Minimal Chat API + UI for Fine‑Tuned Llama

A lean FastAPI service that streams chat completions (OpenAI‑style SSE) while proxying to local inference backends:

- vLLM (GPU preferred) serving a merged HF model directory
- llama.cpp server (CPU‑friendly) serving a quantized GGUF file

No auth or CORS in this baseline. Intended for local usage and experimentation.

## Quick Start

1) Install Python deps (dev):

```
python -m pip install -e .[dev]
```

2) Configure environment:

```
cp configs/.env.example .env
# Edit .env as needed (ports, backend, model paths)
```

3) Start a backend, then run the API:

- vLLM (OpenAI‑compatible server):

```
# Minimal: only set visible GPUs, model dir, and served name.
# Script applies safe defaults: max_model_len=8192, gpu_util=0.8,
# max_num_seqs=32, max_num_batched_tokens=2048, enforce_eager, dtype=float16.
# The API defaults to the same instruction-style prompt format used in /data/jsy/hmr/llmft.
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MERGED_MODEL_OUT=/path/to/merged \
VLLM_MODEL_NAME=local-model \
./scripts/run_vllm_server.sh

# Optional: set explicit tensor parallel size (otherwise inferred from CUDA_VISIBLE_DEVICES)
# VLLM_TENSOR_PARALLEL_SIZE=4 ./scripts/run_vllm_server.sh
```

If you encounter CUDA OOM during sampler warm‑up (rare with the baked‑in defaults):

```
# Example: 4×RTX 4090, small context, reduced concurrency, eager mode
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MERGED_MODEL_OUT=./llama3.1-8b-merged \
VLLM_MODEL_NAME=local-model \
VLLM_TENSOR_PARALLEL_SIZE=4 \
./scripts/run_vllm_server.sh
```

If you want chat-tuned behavior instead of the instruction-style prompting used by /data/jsy/hmr/llmft, opt back into chat mode and provide a template when needed:

```
INFERENCE_PROMPT_FORMAT=chat \
VLLM_CHAT_TEMPLATE=/path/to/your_chat_template.jinja \
CUDA_VISIBLE_DEVICES=0,1,2,3 MERGED_MODEL_OUT=./llama3.1-8b-merged ./scripts/run_vllm_server.sh
```

To tweak sampling, you can still set stop sequences, `top_p`, and mild penalties:

```
INFERENCE_TOP_P=0.9 \
VLLM_STOP="<|eot_id|>,<|end_of_text|>" \
OPENAI_FREQUENCY_PENALTY=0.2 OPENAI_PRESENCE_PENALTY=0.0 \
CUDA_VISIBLE_DEVICES=0,1,2,3 MERGED_MODEL_OUT=./llama3.1-8b-merged ./scripts/run_vllm_server.sh
```

- llama.cpp server (GGUF):

```
# Either point at a concrete GGUF file…
GGUF_MODEL=/path/to/model-Q4_K_M.gguf ./scripts/run_llamacpp_server.sh
# …or let it pick the first .gguf under GGUF_OUT
GGUF_OUT=./gguf-out ./scripts/run_llamacpp_server.sh
```

4) In another shell, run the API:

```
uvicorn llm_ft.api:app --reload --host 0.0.0.0 --port 8000
```

5) Open the UI at `http://localhost:8000/` and send a message. The page streams tokens via SSE from `/api/chat`.

Tip: Use `./scripts/check_backends.py` to verify the two backends: vLLM `GET /v1/models` and llama.cpp `GET /health`.

## One‑shot Dev Helper

`scripts/dev.sh` loads `.env`, starts your selected backend (default vLLM), then runs the API with auto‑reload:

```
# In .env set MODEL_BACKEND=vllm or llama_cpp and the relevant paths/ports
./scripts/dev.sh
```

## Preparing Models

### Merge QLoRA into Base (HF directory)

Use the wrapper CLI that calls into `llm_ft.merge`.

```
# Env‑based example
BASE_MODEL_PATH=/path/to/base \
LORA_ADAPTER_PATH=/path/to/adapter \
MERGED_MODEL_OUT=./merged-model \
python scripts/merge_lora.py --dtype float16 --device cpu

# Or flags
python scripts/merge_lora.py \
  --base /path/to/base \
  --adapter /path/to/adapter \
  --out ./merged-model \
  --dtype float16 --device auto
```

Expected output directory contains `config.json`, tokenizer files, and at least one `model-*.safetensors`.

### Convert to GGUF (for llama.cpp)

Wraps llama.cpp’s `convert_hf_to_gguf.py` then optionally quantizes:

```
MERGED_MODEL_OUT=./merged-model \
GGUF_OUT=./gguf-out \
LLAMACPP_DIR=~/src/llama.cpp \
python scripts/convert_to_gguf.py --model-name my-llama3-sft --quant Q4_K_M
```

If `quantize` is found under `LLAMACPP_DIR`, produces a `*-Q4_K_M.gguf`; otherwise keeps an f16 file.

## Configuration

All runtime is driven by environment variables. See `configs/.env.example` for a complete, commented set.

- API: `API_HOST`, `API_PORT`, `LOG_LEVEL`, `CHAT_TIMEOUT`
- Backend select: `MODEL_BACKEND=vllm|llama_cpp`
- Shared inference behavior: `INFERENCE_PROMPT_FORMAT=instruction|chat`, `INFERENCE_TOP_P`
  - Default `instruction` mode matches `/data/jsy/hmr/llmft` and uses `### Instruction / ### Input / ### Response` prompts
- vLLM: `VLLM_HOST`, `VLLM_PORT`, `VLLM_MODEL_NAME` (or `OPENAI_MODEL`)
  - Script defaults (baked into `scripts/run_vllm_server.sh`):
    - `--max-model-len 8192`, `--gpu-memory-utilization 0.8`
    - `--max-num-seqs 32`, `--max-num-batched-tokens 2048`, `--enforce-eager`, `--dtype float16`
  - Still configurable if exported before running the script:
    - `VLLM_MAX_MODEL_LEN`, `VLLM_GPU_MEMORY_UTILIZATION`, `VLLM_MAX_NUM_SEQS`, `VLLM_MAX_NUM_BATCHED_TOKENS`, `VLLM_ENFORCE_EAGER`, `VLLM_DTYPE`, `VLLM_CHAT_TEMPLATE`
    - Optional: `VLLM_SWAP_SPACE`, `VLLM_QUANTIZATION`
    - Parallelism: `VLLM_TENSOR_PARALLEL_SIZE` (else inferred from `CUDA_VISIBLE_DEVICES`)
  - API request tuning via env (consumed by API -> local backends):
    - `VLLM_STOP` (comma-separated stop strings, e.g., `<|eot_id|>,<|end_of_text|>`)
    - `OPENAI_FREQUENCY_PENALTY` / `OPENAI_PRESENCE_PENALTY` (floats, vLLM only)
- llama.cpp: `LLAMA_HOST`, `LLAMA_PORT`
- Local paths used by scripts: `MERGED_MODEL_OUT`, `GGUF_OUT`, `GGUF_MODEL`, `LLAMACPP_DIR`

## API Endpoints

- `GET /api/health` → `{status:"ok", app:"llm-ft", version, time}`
- `POST /api/chat` → `text/event-stream` (OpenAI‑style chunks). Body:

```
{
  "messages": [{"role": "user", "content": "你好"}],
  "temperature": 0.7,
  "max_tokens": 512,
  "stream": true
}
```

Server streams lines like `data: {"choices":[{"delta":{"content":"..."}}]}` and ends with `data: [DONE]`.

## Docker

Build the minimal API image (backends run outside):

```
docker build -t llm-ft-api:local .
docker run --rm -p 8000:8000 \
  -e MODEL_BACKEND=vllm -e VLLM_HOST=host.docker.internal -e VLLM_PORT=8001 \
  -e VLLM_MODEL_NAME=local-model \
  llm-ft-api:local
```

Optional Compose file `docker-compose.yml` is provided to launch the API and point to externally run backends. On Linux, replace `host.docker.internal` with your host IP or add backend services.

## Development

- Lint/format: `ruff check .` and `ruff format .`
- Tests: `pytest -q` (SSE connectivity test monkeypatches the backend)
- Type check (optional): `mypy src`

## Troubleshooting / FAQ

- API says “request timeout” in stream
  - Increase `CHAT_TIMEOUT` or reduce `max_tokens`/`temperature`.
- vLLM returns 404/400 for completion requests
  - Ensure the OpenAI server is running and `VLLM_MODEL_NAME` (or `OPENAI_MODEL`) matches what vLLM serves.
- vLLM raises ValueError about KV cache being larger than available (e.g., needs ~16GiB for 131072, available ~5GiB)
  - Lower `VLLM_MAX_MODEL_LEN` to a safe value (e.g., `38000` or `32768`).
  - Increase `VLLM_GPU_MEMORY_UTILIZATION` moderately (e.g., `0.94–0.96`).
  - If using multiple GPUs, ensure `CUDA_VISIBLE_DEVICES` is set; the script infers `--tensor-parallel-size`.
  - Optionally set `VLLM_SWAP_SPACE=8` to spill some KV to CPU (trades throughput for capacity).
  - Example:
    - `CUDA_VISIBLE_DEVICES=2,3,4,5,6 VLLM_MAX_MODEL_LEN=38000 VLLM_GPU_MEMORY_UTILIZATION=0.96 VLLM_SWAP_SPACE=8 ./scripts/run_vllm_server.sh`
- vLLM hits `CUDA out of memory occurred when warming up sampler with 256 dummy req`
  - Reduce scheduler limits: set `VLLM_MAX_NUM_SEQS=32` and/or `VLLM_MAX_NUM_BATCHED_TOKENS=2048`.
  - Optionally disable CUDA graphs warm‑up: set `VLLM_ENFORCE_EAGER=1` (lower peak mem; some throughput trade‑off).
  - Ensure `VLLM_TENSOR_PARALLEL_SIZE` matches your GPU count (e.g., `4` for 4×4090) and set `VLLM_DTYPE=float16`.
- vLLM raises `ChatTemplateResolutionError` on Transformers >=4.44
  - This only matters when `INFERENCE_PROMPT_FORMAT=chat`.
  - Either supply `VLLM_CHAT_TEMPLATE`, add a matching `"chat_template"` to `<MODEL_DIR>/tokenizer_config.json`, or switch back to `INFERENCE_PROMPT_FORMAT=instruction` for the `/data/jsy/hmr/llmft`-style SFT models.
- llama.cpp server starts but no tokens stream
  - Verify the server endpoint `/completion` and that your GGUF file loads; check server logs for template/ctx warnings.
- Connection works but UI shows nothing
  - Open DevTools → Network for `/api/chat`, confirm `content-type: text/event-stream` and presence of `data:` lines.
- Import/Module errors when running from repo root
  - Use `uvicorn llm_ft.api:app` (the project sets `PYTHONPATH` when containerized; in dev, run from repo root or set `PYTHONPATH=./src`).

## Security Notes

This baseline intentionally omits auth and CORS and is for local use only. Do not expose it to the public internet without adding authentication, CORS restrictions, and rate limiting.

## Project Structure

- `src/` — FastAPI app, backend adapters, logging utils
- `static/` — minimal chat UI (SSE via fetch)
- `scripts/` — merge/convert helpers, backend runners, dev helper
- `configs/` — `.env.example` and (optional) YAMLs
- `tests/` — minimal health and SSE tests
- `data/` — local datasets or artifacts (git‑ignored)
