# 最简而稳健的技术栈建议

## 原则
- 优先选择成熟组件；尽量单进程/少容器；可平滑升级到多副本。
- 默认启用流式输出（SSE）、基础鉴权、限流与可观测性。

## 推理与后端
- 首选（GPU）：vLLM（加载微调后的 Llama 3 safetensors 权重），高并发、支持张量并行。
- 备选（CPU/轻量）：llama.cpp server（GGUF 量化），内存占用低、部署简单。
- 运行方式：Docker 镜像 + `--gpus all`（GPU 场景）；以环境变量配置 `MODEL_PATH`、`MODEL_BACKEND`。

## API 层
- 框架：FastAPI（Python 3.10+）。优势：类型标注、依赖注入、SSE 支持、生态完善。
- 服务器：Uvicorn（`uvicorn app:app --workers 1 --http h11`）单进程足够；需要时再增加副本。
- 功能：
  - 鉴权：简单 Bearer Token。
  - 限流：`slowapi`（基于 `limits`）按 IP + API Key。
  - 日志：`structlog`/标准 JSON 日志；错误单独通道。
  - 指标：`prometheus-fastapi-instrumentator` 或自定义 `/metrics`。

## 前端
- 极简：静态 HTML + 原生 JS（`EventSource` 订阅 SSE），CSS 可选 Tailwind（CDN）。
- 构建：无需构建工具；由 FastAPI 静态目录或 Caddy/Nginx 直接服务。

## 数据与配置
- 会话与审计：SQLite（本地单文件，`sqlite3`），表：`sessions`、`messages`（可选）。
- 配置：环境变量 + `configs/*.yaml`；提供 `.env.example`。

## 反向代理与部署
- 反向代理：Caddy（自动 TLS，配置简洁）或 Nginx（更通用）。
- 部署：Docker Compose（`api`、`inference`、`proxy` 三服务），单机起步，后续通过增加副本扩展。
- 监控：Prometheus（可选）拉取 `/metrics`；健康检查 `/api/health`。

## 本地开发
- 安装：`python -m pip install -e .[dev]`；运行：`uvicorn app:app --reload`。
- 推理后端：本机启动 vLLM/llama.cpp server，API 通过环境变量指向其 `HOST:PORT`。

## 替代与扩展
- 托管推理：Falcon, Together, OpenRouter（以最少自运维换取稳定性）。
- 前端 SPA：若需更复杂 UI，可换 React/Vite，但默认不必引入。
