# Start the engine on Windows (Vulkan release build).
# Usage: .\serve.ps1 [-Model C:\models\Qwen4-35B-A3B-Q4_K_M.gguf] [-Port 8080]
param(
  [string]$Model = "C:\models\Qwen4-35B-A3B-Q4_K_M.gguf",
  [int]$Port = 8080,
  [string]$Server = "$PSScriptRoot\..\build\bin\Release\llama-server.exe"
)
if (!(Test-Path $Model)) { throw "model not found: $Model" }
if (!(Test-Path $Server)) { throw "llama-server not found: $Server (build with -DGGML_VULKAN=ON)" }
& $Server -m $Model -ngl 999 -fa on -c 131072 -b 4096 -ub 1024 `
  --host 127.0.0.1 --port $Port --alias qwen4-local --jinja
