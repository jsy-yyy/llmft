% 交互式大语言模型网页系统设计文档

## 1. 目标与范围
- 面向外部用户，提供与微调后的 Llama 3 模型的对话能力。
- 优先级：简单、稳健、易部署，支持流式输出与基础鉴权。
- 单机即可运行（GPU 优先），支持后续水平扩展。

## 2. 架构总览
```
[Browser UI]
   │  HTTPS (SSE/Web)
   ▼
[API 服务 (FastAPI)] ──> [推理后端(vLLM/llama.cpp server)]
   │  SQLite/文件日志
   ▼
[日志与指标(exporter)]  ──> [Prometheus/日志收集(可选)]
```

## 3. 组件说明
- 前端：极简聊天界面（原生 HTML + JS），使用 SSE 展示令牌流。
- API 层：FastAPI 提供 `/api/chat`（SSE）与 `/api/health`，统一鉴权、速率限制、日志与错误处理。
- 推理后端：
  - GPU：vLLM 直接加载微调权重（safetensors），高吞吐、支持并发。
  - CPU/低资源：llama.cpp server（GGUF 量化）稳定且易部署。
- 存储与日志：结构化访问日志与会话摘要存入 SQLite（单文件即可）；敏感内容可仅计数不落盘。
- 监控：进程健康检查 `/api/health`；导出基础指标（QPS、延迟、失败率）。

## 4. 数据流与协议
1) 浏览器发起 `POST /api/chat`（或 `GET /api/chat/stream`）携带消息列表与参数（如温度、max_tokens）。
2) API 将请求转发给推理后端，开启流式回传（SSE）。
3) 前端逐令牌渲染，用户可中途取消；API 记录概要日志。

## 5. 关键接口
- 请求体（简化）：
```json
{
  "messages": [{"role": "user", "content": "..."}],
  "system": "可选系统提示",
  "temperature": 0.7,
  "max_tokens": 512,
  "stream": true
}
```
- 响应：SSE 事件流（`data: {"delta": "字片段"}`），最终事件包含完整汇总与用量统计。

## 6. 配置与运行
- 环境变量：`MODEL_BACKEND(vllm|llama_cpp)`, `MODEL_PATH`, `PORT`, `API_KEY`, `MAX_TOKENS`。
- Docker 单容器运行：内含 API 与静态前端；GPU 使用 `--gpus all`。
- 反向代理（Caddy/Nginx）负责 TLS 与压缩；内网仅开放 API 端口。

## 7. 安全与合规
- 简单鉴权：`Authorization: Bearer <token>`；CORS 只允许受信来源。
- 不记录原始敏感文本（或可开关）；错误与慢查询单独记录。
- 限流：按 IP 与 API Key 令牌桶策略。

## 8. 可扩展性与风险
- 通过副本数横向扩展 API；推理后端可多实例并做简单负载均衡。
- 风险：显存不足/权重不匹配、长对话上下文超限；通过配置提示与请求上限缓解。

