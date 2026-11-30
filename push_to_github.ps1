<#
.SYNOPSIS
    Stages, commits, and pushes local updates to GitHub.
.EXAMPLE
    .\push_to_github.ps1
    .\push_to_github.ps1 -Message "Update backtest parameters"
#>
param(
    [Parameter(Position = 0)]
    [string]$Message = ""
)

$ErrorActionPreference = "Stop"

function Invoke-Git {
    param([Parameter(Mandatory)][string[]]$Args)
    & git @Args
    if ($LASTEXITCODE -ne 0) {
        throw "git $($Args -join ' ') failed with exit code $LASTEXITCODE."
    }
}

Push-Location $PSScriptRoot
try {
    $branch = (& git rev-parse --abbrev-ref HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($branch)) {
        throw "Failed to determine current git branch."
    }

    $status = & git status --porcelain
    if ($LASTEXITCODE -ne 0) {
        throw "git status failed."
    }

    if ($status) {
        Write-Host "Pending changes:" -ForegroundColor Cyan
        & git status --short

        if ([string]::IsNullOrWhiteSpace($Message)) {
            $inputMsg = Read-Host "`nCommit message (press Enter for default)"
            if ([string]::IsNullOrWhiteSpace($inputMsg)) {
                $Message = "Update $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
            } else {
                $Message = $inputMsg.Trim()
            }
        }

        Invoke-Git @("add", "-A")
        Invoke-Git @("commit", "-m", $Message)
    } else {
        Write-Host "No local changes to commit. Checking for unpushed commits..." -ForegroundColor Yellow
    }

    Write-Host "Pushing '$branch' to origin..." -ForegroundColor Cyan
    Invoke-Git @("push", "origin", $branch)
    Write-Host "Successfully pushed '$branch' to GitHub." -ForegroundColor Green
}
finally {
    Pop-Location
}
