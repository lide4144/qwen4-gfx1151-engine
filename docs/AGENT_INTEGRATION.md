# Connecting agents to this engine

`llama-server` exposes an **OpenAI-compatible API**, so anything that can talk to
OpenAI can use this engine. Recommended presets:

```bash
scripts/serve.sh                       # chat/agent preset: 131072 ctx, f16 KV, wide prefill
scripts/serve.sh --port 8080 --dashboard
```

- Chat completions: `POST http://HOST:8080/v1/chat/completions`
- Completions: `POST http://HOST:8080/v1/completions`
- Models: `GET /v1/models`, health: `GET /health`, slots: `GET /slots`, metrics: `GET /metrics`
- No API key by default; set `--api-key` (and pass `Authorization: Bearer ...`) if the
  port is exposed beyond localhost.

## 1. Generic OpenAI client

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = c.chat.completions.create(model="qwen4-local",
      messages=[{"role":"user","content":"用一句话解释 MoE"}], max_tokens=256)
print(r.choices[0].message.content)
```

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen4-local",
  "messages":[{"role":"user","content":"hello"}],
  "max_tokens":128
}'
```

## 2. Codex CLI (OpenAI-compatible provider)

`~/.codex/config.toml`:
```toml
model = "qwen4-local"
model_provider = "qwen4"
[model_providers.qwen4]
name = "Qwen4 local"
base_url = "http://127.0.0.1:8080/v1"
env_key = "QWEN4_API_KEY"   # set to "none"
wire_api = "chat"
```
Then `export QWEN4_API_KEY=none` and run `codex`. Keep prompts short enough for the
context you started the server with; tool-calling works through the OpenAI schema.

## 3. Cline / Continue / Roo Code (VS Code)

- Provider: **OpenAI Compatible**
- Base URL: `http://127.0.0.1:8080/v1`
- API Key: `none`
- Model ID: `qwen4-local` (or the `--alias` you passed)

## 4. Open WebUI / LobeChat / LibreChat

Open WebUI: Settings → Connections → OpenAI API → URL `http://127.0.0.1:8080/v1`,
key `none`, then select the model in the model picker. For Dockerized UIs on the
same host use `http://host.docker.internal:8080/v1` and start the server with
`--host 0.0.0.0`.

## 5. DSH (DeepSeek Harness) / OpenClaw / other agent runtimes

Add an OpenAI-compatible provider:
- base_url: `http://127.0.0.1:8080/v1`
- model: `qwen4-local`
- api key: `none`

For agent workloads prefer the **agent preset** (`scripts/serve.sh --profile agent`):
it uses `-c 131072`, f16 KV, `-fa on`, no thinking restrictions, and a single
sequence (concurrent slots reduce KV headroom on a 124 GB box).

## 6. MCP / tool use

- llama-server supports OpenAI tool calling (pass `tools`/`tool_choice`; the model
  template must support it — use `--jinja` and a Qwen4 chat template).
- For MCP servers, put an OpenAI-compatible client in front (e.g. any MCP host that
  accepts a custom OpenAI base URL), or bridge with `mcp-proxy`-style gateways.
- Long tool outputs: keep `-c` large and use `--cache-reuse` friendly prompts.

## 7. Multi-model / routing

The server can host multiple models via `llama-server --model a.gguf --model b.gguf`
(router mode) or run several instances on different ports behind an OpenAI-compatible
gateway (LiteLLM, one-api, CLIProxyAPI). This box comfortably runs one 35B-A3B at a
time; route small utility models to a separate port.

## 8. Benchmarks as a service

`scripts/serve.sh --bench` runs llama-bench instead of the server; useful for
monitoring after driver/ROCm updates. Keep one GPU job at a time on Strix Halo
(thermal throttling above ~92 °C).
