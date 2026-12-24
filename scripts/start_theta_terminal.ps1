<#
.SYNOPSIS
    Launch local Theta Terminal v3 (REST API, WebSocket FPSS, and native MCP server)
    reading THETADATA_API_KEY from the repository root .env file.

.EXAMPLE
    .\scripts\start_theta_terminal.ps1
#>
param(
    [switch]$Background
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$TermDir = Join-Path $RepoRoot "tools\theta_terminal"
$JarPath = Join-Path $TermDir "ThetaTerminalv3.jar"

if (-not (Test-Path $JarPath)) {
    throw "ThetaTerminalv3.jar not found at $JarPath. Download from https://downloads.thetadata.us/ThetaTerminalv3.jar"
}

Write-Host "Starting Theta Terminal v3 (REST http://127.0.0.1:25503/v3 | WS ws://127.0.0.1:25520/v1/events | MCP http://127.0.0.1:25503/mcp/sse)"
Write-Host "NOTE: Stop this terminal before running direct Python ThetaClient scripts (single active session per API key)."

if ($Background) {
    & (Join-Path $RepoRoot ".venv\Scripts\python.exe") (Join-Path $RepoRoot "thetadata_cli.py") terminal start
} else {
    Push-Location $TermDir
    try {
        & java -jar $JarPath --dotenv-dir $RepoRoot
    } finally {
        Pop-Location
    }
}
