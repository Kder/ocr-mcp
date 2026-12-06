$ErrorActionPreference = 'Stop'
$env:UV_CACHE_DIR = Join-Path $PSScriptRoot 'runtime\uv-cache'
$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    uv venv (Join-Path $PSScriptRoot '.venv') --python 3.12
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create Python environment.' }
}
uv pip install --python $pythonPath -r (Join-Path $PSScriptRoot 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Failed to install PaddleOCR.' }
