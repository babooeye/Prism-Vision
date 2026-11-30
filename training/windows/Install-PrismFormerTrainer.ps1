$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $RepoRoot

Write-Host ''
Write-Host 'Prism Vision - PrismFormer Trainer setup' -ForegroundColor Cyan
Write-Host 'This creates a local .venv and installs the training dependencies.'
Write-Host 'It does not download a dataset or start training.'
Write-Host ''

$Python = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.11 --version *> $null
    if ($LASTEXITCODE -eq 0) { $Python = 'py -3.11' }
}
if (-not $Python -and (Get-Command python -ErrorAction SilentlyContinue)) {
    & python -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)" *> $null
    if ($LASTEXITCODE -eq 0) { $Python = 'python' }
}
if (-not $Python) {
    throw 'Python 3.11 was not found. Install 64-bit Python 3.11 from python.org, enable the Python Launcher, then run this setup again.'
}

if (-not (Test-Path '.venv\Scripts\python.exe')) {
    if ($Python -eq 'py -3.11') { & py -3.11 -m venv .venv }
    else { & python -m venv .venv }
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the virtual environment.' }
}
$VenvPython = Join-Path $RepoRoot '.venv\Scripts\python.exe'
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed.' }

Write-Host 'Choose the PyTorch build:' -ForegroundColor Yellow
Write-Host '  1. NVIDIA CUDA 12.1 (try this for the GTX 960M; requires a compatible NVIDIA driver)'
Write-Host '  2. CPU-only (slower, but works without CUDA)'
$Choice = Read-Host 'Enter 1 or 2 [1]'
if ([string]::IsNullOrWhiteSpace($Choice)) { $Choice = '1' }
if ($Choice -eq '1') {
    & $VenvPython -m pip install 'torch==2.5.1' --index-url 'https://download.pytorch.org/whl/cu121'
} elseif ($Choice -eq '2') {
    & $VenvPython -m pip install 'torch==2.5.1' --index-url 'https://download.pytorch.org/whl/cpu'
} else {
    throw 'Choose 1 or 2, then run setup again.'
}
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }

& $VenvPython -m pip install -r 'training\requirements.txt'
if ($LASTEXITCODE -ne 0) { throw 'Training dependency installation failed.' }

Write-Host ''
Write-Host 'Checking PyTorch and CUDA...' -ForegroundColor Cyan
& $VenvPython -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available')"
if ($LASTEXITCODE -ne 0) { throw 'PyTorch verification failed.' }
Write-Host ''
Write-Host 'Setup finished. Your dataset has not been changed.' -ForegroundColor Green
