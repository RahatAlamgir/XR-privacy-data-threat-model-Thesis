
# Download-Alyx.ps1
# Robust, resumable downloader for "Who Is Alyx?" dataset using Git + DVC.
# Works on Windows PowerShell 5+ and PowerShell 7+.

param(
    [string]$RepoUrl = "https://github.com/cschell/who-is-alyx.git",
    [string]$TargetDir = "$PWD\who-is-alyx",
    [int]$MaxAttempts = 20,
    [int]$Jobs = 4
)

function Write-Section($msg) {
    Write-Host ("`n==== {0} ====" -f $msg) -ForegroundColor Cyan
}

function Ensure-Program($name, $checkArgs, $installHint) {
    Write-Host "Checking $name... " -NoNewline
    try {
        & $name $checkArgs | Out-Null
        Write-Host "OK"
        return $true
    } catch {
        Write-Warning "$name not found."
        Write-Host $installHint -ForegroundColor Yellow
        return $false
    }
}

# 1) Ensure Git
$gitOk = Ensure-Program "git" "--version" "Install Git from https://git-scm.com/download/win then re-run this script."
if (-not $gitOk) { exit 1 }

# 2) Ensure Python
$pyOk = Ensure-Program "python" "--version" "Install Python 3.10+ from https://www.python.org/downloads/windows/ (check 'Add Python to PATH')."
if (-not $pyOk) { exit 1 }

# 3) Create virtual environment (local, avoids system conflicts)
Write-Section "Setting up Python virtual environment"
$venvPath = Join-Path $TargetDir ".venv"
if (-not (Test-Path $TargetDir)) { New-Item -ItemType Directory -Path $TargetDir | Out-Null }
if (-not (Test-Path $venvPath)) {
    python -m venv $venvPath
}
$activate = Join-Path $venvPath "Scripts\Activate.ps1"
. $activate

# 4) Install DVC with common remote backends (covers most cases)
Write-Section "Installing DVC (+ backends)"
pip install --upgrade pip > $null
pip install "dvc[s3,gdrive,azure,gs,ssh]" > $null

# 5) Clone (with retry) if needed
Write-Section "Cloning repository"
if (-not (Test-Path (Join-Path $TargetDir ".git"))) {
    $attempt = 1
    while ($attempt -le 5) {
        try {
            git clone --depth 1 $RepoUrl $TargetDir
            break
        } catch {
            Write-Warning "git clone failed (attempt $attempt). Retrying in 5s..."
            Start-Sleep -Seconds 5
            $attempt++
            if ($attempt -gt 5) { throw "git clone failed after 5 attempts." }
        }
    }
} else {
    Write-Host "Repo already present. Fetching latest pointers..."
    Push-Location $TargetDir
    git fetch --all --prune
    git reset --hard origin/HEAD
    Pop-Location
}

# 6) DVC pull with robust retry + exponential backoff
Write-Section "Starting DVC pull (resumable)"
Push-Location $TargetDir

# Improve reliability on flaky networks
git config --global http.postBuffer 524288000 | Out-Null
git config --global http.lowSpeedLimit 1000 | Out-Null
git config --global http.lowSpeedTime 120 | Out-Null

# Show remotes for debugging
Write-Host "DVC remotes:"
dvc remote list

$attempt = 1
$delay = 3
while ($attempt -le $MaxAttempts) {
    Write-Host ("dvc pull attempt {0}/{1} with --jobs {2}" -f $attempt, $MaxAttempts, $Jobs) -ForegroundColor Green
    $pull = Start-Process -FilePath "dvc" -ArgumentList "pull","--jobs",$Jobs,"-v" -NoNewWindow -PassThru -Wait
    # Check if everything is up-to-date
    $status = & dvc status -c
    if ($LASTEXITCODE -eq 0 -and ($status -match "Data is up to date" -or $status -eq "")) {
        Write-Host "All data pulled successfully."
        break
    } else {
        Write-Warning "Partial/failed pull or remaining files detected."
        Write-Host "Waiting $delay seconds before retry..."
        Start-Sleep -Seconds $delay
        $delay = [Math]::Min($delay * 2, 120) # cap at 2 min
        $attempt++
        continue
    }
}

if ($attempt -gt $MaxAttempts) {
    Write-Error "DVC pull did not complete after $MaxAttempts attempts. You can re-run this script; it will resume."
    Exit 2
}

# 7) Optional: verify cache integrity
Write-Section "Verifying cache (optional)"
dvc doctor
dvc status -c

Pop-Location

Write-Section "Done"
Write-Host "Dataset available at: $TargetDir"
Write-Host "To re-run later (it will resume), just execute this script again."
