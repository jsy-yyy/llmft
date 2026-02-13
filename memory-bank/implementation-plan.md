# 实施计划（基础版）

以下步骤基于 design-document.md 与 tech-stack.md，结合你的确认：
- 首版同时提供 vLLM 与 llama.cpp；
- 微调权重为 QLoRA 增量权重，需合并；llama.cpp 需量化为 GGUF；
- API 使用 SSE，事件为 OpenAI 风格；前端采用 fetch 流；
- 不启用鉴权与 CORS；
每步均包含明确的正确性验证。全程禁止提交机密与数据集。

## 0. 准备与约定
- 设定目录：`src/`, `tests/`, `static/`, `configs/`, `scripts/`, `data/`（git 忽略）。
- 环境变量：`MODEL_BACKEND`, `MODEL_PATH`, `API_HOST`, `API_PORT`, `API_KEY`。
- 正确性测试：执行列出的命令并对比预期输出或状态码。

## 1. 初始化仓库结构
- 动作：创建上述目录与占位文件（如 `configs/.keep`、`static/.keep`）。
- 验证：运行 `ls -al src tests static configs scripts data`，确保目录存在且无误。

## 2. Python 项目与依赖
- 动作：创建 Python 项目配置，运行依赖：FastAPI、Uvicorn、httpx、pydantic；合并与转换依赖：transformers、peft、accelerate、safetensors；可选：vllm；开发依赖：pytest、ruff、mypy（如使用）。
- 动作：安装依赖并启用本地可编辑安装。
- 验证：
  - 运行 `python -V` 显示期望版本（≥3.10）。
  - 运行 `uvicorn --version`、`pytest --version`、`ruff --version` 输出版本号。

## 3. 模型准备：合并 QLoRA 权重
- 动作：准备环境变量：`BASE_MODEL_PATH`（基座 HF 模型目录）、`LORA_ADAPTER_PATH`（QLoRA 适配器目录）、`MERGED_MODEL_OUT`（合并输出目录）。
- 动作：编写并运行合并流程（将 LoRA 权重合并到基座，导出为 HF safetensors；包含 `config.json`、`tokenizer.json`、`model-*.safetensors`）。
- 验证：
  - 目录 `MERGED_MODEL_OUT` 存在且包含 `config.json`、`tokenizer.json`、至少一个 `model-*.safetensors`。
  - 使用 vLLM（见后续）加载该目录能通过 `/v1/models` 列表检查。

## 4. 模型量化：转换为 GGUF（供 llama.cpp）
- 动作：获取/构建 llama.cpp 转换脚本，执行 HF→GGUF 转换，输出量化文件（默认 `Q4_K_M`），环境变量：`GGUF_OUT`。
- 验证：
  - `GGUF_OUT` 路径存在目标 `.gguf` 文件（文件名含 `Q4_K_M`）。
  - 使用 llama.cpp server 加载该 GGUF 文件能启动并通过健康检查。

## 5. 启动推理后端（同时提供）
- 动作：启动 vLLM OpenAI 兼容服务：监听 `:8001`，指向 `MERGED_MODEL_OUT`；记录启动日志。
- 动作：启动 llama.cpp server：监听 `:8002`，指向 `GGUF_OUT`；记录启动日志。
- 验证：
  - vLLM：`GET http://localhost:8001/v1/models` 返回 200 且包含模型名称。
  - llama.cpp：`GET http://localhost:8002/health`（或根路径）返回 200。

## 6. 搭建 FastAPI 基础服务
- 动作：在 `src/` 创建应用入口，提供：
  - `GET /api/health` 返回健康状态。
  - 静态目录 `static/` 挂载为根路径用于前端页面访问。
- 验证：
  - 启动开发服务（监听 `:8000`）。
  - 请求 `GET http://localhost:8000/api/health` 返回 200 和健康信息。
  - 访问 `http://localhost:8000/` 能加载静态页面占位符。

## 7. 实现聊天流式接口（SSE，OpenAI 风格）
- 动作：在 API 中提供 `POST /api/chat`，响应头设为 `text/event-stream`，按 OpenAI 风格发送事件（逐 token 的 `data: {"choices":[{"delta":{"content":"…"}}]}`；结束发送 `data: [DONE]`）。
- 动作：支持参数：`messages`（数组）、`temperature`、`max_tokens`；支持取消与超时；不做鉴权；禁用/不配置 CORS。
- 动作：后端适配层：通过环境变量选择目标推理后端（默认 vLLM），将请求转发至对应地址端口；对响应进行统一流式转封装为 OpenAI 事件格式。
- 验证：
  - 使用 `curl -N` 发送最小对话，请求返回以 `data: ` 开头的多行事件；最后一行为 `data: [DONE]`。
  - 事件 JSON 中包含 `choices[0].delta.content` 字段，逐行有内容增长。

（已确认：本版不启用鉴权与 CORS，无需此步骤）

- 动作：在 `static/` 创建简易聊天页：输入框、发送按钮、消息列表、停止按钮；使用浏览器 `fetch` + ReadableStream 读取 SSE 文本流，逐行解析 `data: ...` 并渲染；无需授权头。
- 验证：
  - 通过浏览器访问首页，发送一条消息，页面实时显示生成内容。
  - 打开开发者工具 Network 面板，看到响应以 `text/event-stream` 持续传输并逐行追加。

- 动作：提供 `.env.example`（包含必要变量）与本地启动脚本（如 `scripts/dev.sh`）加载 `.env` 并启动 API 与所选推理后端（默认 vLLM）。
- 验证：
  - 复制 `.env.example` 为 `.env`，修改端口与模型路径，启动后服务端口生效。

## 9. 日志与基本观测
- 动作：启用结构化日志（JSON 行），记录请求 ID、延迟、状态码、后端耗时；错误日志区分输出通道。
- 验证：
  - 完成一轮对话，日志中包含上述关键字段；异常时产生日志并含错误信息。

## 10. 基础质量检查
- 动作：添加最小化测试用例：健康检查、鉴权校验、SSE 接口可连通（可使用短超时时间进行连通性测试）。
- 动作：配置 lint 与（可选）类型检查规则并运行。
- 验证：
  - 运行 `pytest -q` 全部通过。
  - 运行 `ruff check .` 无阻塞错误；（可选）`mypy src` 通过核心模块检查。

- 动作：创建 `Dockerfile` 与 `.dockerignore`，以最小镜像打包 API 与静态资源；通过环境变量连接外部推理后端。可选：`docker-compose.yml` 同时编排 vLLM(:8001) 与 llama.cpp(:8002)。
- 验证：
  - 运行镜像并映射端口；`curl http://localhost:8000/api/health` 返回 200。
  - 在容器外访问首页，聊天流程可用。

## 12. 交付与文档
- 动作：更新 `README.md`：启动推理后端、配置 `.env`、启动 API、打开前端、常见问题。
- 验证：
  - 新开发者按照文档能够在本机 30 分钟内完成部署与首个对话。

---

后续进阶（暂不实施）：
- 速率限制与配额、会话持久化（SQLite）、会话管理 UI。
- 指标导出 `/metrics`（Prometheus）、反向代理与 TLS、灰度与多模型路由。
