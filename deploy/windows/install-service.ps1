# Install the engine + dashboard as Windows services with NSSM.
# 1) winget install nssm   (or download nssm.exe and put it on PATH)
# 2) powershell -ExecutionPolicy Bypass -File install-service.ps1
param(
  [string]$Root = (Resolve-Path "$PSScriptRoot\..\..").Path,
  [string]$Model = "C:\models\Qwen4-35B-A3B-Q4_K_M.gguf",
  [int]$Port = 8080,
  [int]$DashPort = 8090
)
$Nssm = (Get-Command nssm -ErrorAction SilentlyContinue).Source
if (-not $Nssm) { throw "nssm not found: winget install nssm" }
$Pwsh = (Get-Command pwsh -ErrorAction SilentlyContinue).Source
if (-not $Pwsh) { $Pwsh = (Get-Command powershell).Source }
& $Nssm install Qwen4Engine $Pwsh "-ExecutionPolicy Bypass -File `"$Root\deploy\windows\serve.ps1`" -Model `"$Model`" -Port $Port"
& $Nssm set Qwen4Engine AppDirectory $Root
& $Nssm set Qwen4Engine Start SERVICE_AUTO_START
& $Nssm set Qwen4Engine AppStdout "$Root\engine.log"
& $Nssm set Qwen4Engine AppStderr "$Root\engine.err.log"
& $Nssm start Qwen4Engine

$py = (Get-Command python).Source
& $Nssm install Qwen4Dashboard $py "$Root\scripts\dashboard.py"
& $Nssm set Qwen4Dashboard AppDirectory $Root
& $Nssm set Qwen4Dashboard AppEnvironmentExtra "LLAMA_URL=http://127.0.0.1:$Port" "DASH_PORT=$DashPort"
& $Nssm set Qwen4Dashboard Start SERVICE_AUTO_START
& $Nssm start Qwen4Dashboard
Write-Host "engine: http://127.0.0.1:$Port   dashboard: http://127.0.0.1:$DashPort"
