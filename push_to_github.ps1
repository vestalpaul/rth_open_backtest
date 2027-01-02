<#
.SYNOPSIS
    Stages, commits, and pushes local updates to GitHub.
.EXAMPLE
    .\push_to_github.ps1
    .\push_to_github.ps1 -Message "Update backtest parameters"
#>
param(
    [Parameter(Position = 0)]
    [string]$Message = "",
    [string[]]$IncludePaths = @()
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

        $blockedPathPattern = '^(?:(?:.*[\\/])?\.env(?:\.(?!example$).*)?$|schwab_token\.json$|.*[\\/]schwab_token\.json$|\.agents[\\/]brain[\\/]handoff\.md$|data(?:[\\/]|$)|outputs(?:[\\/]|$)|(?:.*[\\/])?\.chain_mmap_cache(?:[\\/]|$)|(?:.*[\\/])?\.ohlcv_mmap_cache(?:[\\/]|$))'
        $blockedExtPattern = '\.(?:csv|png|html|sqlite|sqlite3|db)$'
        function Test-BlockedGitPath {
            param([Parameter(Mandatory)][string]$CandidatePath)
            $norm = ($CandidatePath.Trim() -replace '^(?:\.[\\/])+', '')
            return ($norm -match $blockedPathPattern -or $norm -match $blockedExtPattern)
        }

        foreach ($incPath in $IncludePaths) {
            if (-not [string]::IsNullOrWhiteSpace($incPath) -and (Test-BlockedGitPath $incPath)) {
                throw "Refusing to stage blocked IncludePath: $incPath"
            }
        }

        Invoke-Git @("add", "-u")
        if ($IncludePaths.Count -gt 0) {
            Invoke-Git (@("add", "--") + $IncludePaths)
        }
        $staged = @(& git diff --cached --name-only)
        if ($LASTEXITCODE -ne 0) {
            throw "git diff --cached --name-only failed."
        }
        $blockedStaged = @($staged | Where-Object { Test-BlockedGitPath $_ })
        if ($blockedStaged.Count -gt 0) {
            & git reset HEAD -- @blockedStaged *> $null
            throw "Refusing to commit blocked staged path: $($blockedStaged -join ', ')"
        }
        if ($staged.Count -eq 0) {
            Write-Host "No tracked staged changes to commit." -ForegroundColor Yellow
        } else {
            Invoke-Git @("commit", "-m", $Message)
        }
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
