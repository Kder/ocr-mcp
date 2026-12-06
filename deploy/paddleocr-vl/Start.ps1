param([switch]$Http)

$ErrorActionPreference = 'Stop'
$runtimePath = Join-Path $PSScriptRoot 'runtime'
$originalProfile = $env:USERPROFILE
$llamaPath = Join-Path $env:USERPROFILE '.cache\lemonade\bin\llamacpp\vulkan\llama-server.exe'
$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$modelPath = 'D:\Models\PaddleOCR-VL-1.8-GGUF\PaddleOCR-VL-1.8-GGUF.gguf'
$projectorPath = 'D:\Models\PaddleOCR-VL-1.8-GGUF\PaddleOCR-VL-1.8-GGUF-mmproj.gguf'
foreach ($requiredPath in @($llamaPath, $pythonPath, $modelPath, $projectorPath)) {
    if (-not (Test-Path -LiteralPath $requiredPath)) { throw "Missing file: $requiredPath" }
}
New-Item -ItemType Directory -Path $runtimePath -Force | Out-Null

# Paddle's dataset cache has no separate Windows cache setting. Isolate the
# child processes' profile and caches; this does not change the Windows profile.
$env:USERPROFILE = $runtimePath
$env:PADDLE_PDX_CACHE_HOME = Join-Path $runtimePath 'paddlex'
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = 'True'
$env:HF_HOME = Join-Path $runtimePath 'huggingface'
$env:MODELSCOPE_CACHE = Join-Path $runtimePath 'modelscope'
$env:PYTHONIOENCODING = 'utf-8'
$env:NO_PROXY = 'localhost,127.0.0.1'
$llamaProcess = $null
try {
    $models = $null
    try { $models = Invoke-RestMethod 'http://127.0.0.1:8118/v1/models' -TimeoutSec 2 } catch {}
    if ($models) {
        if ('PaddleOCR-VL-1.8-0.9B' -notin $models.data.id) {
            throw 'Port 8118 is serving a different model.'
        }
    } else {
        $llamaArgs = @('--model', ('"{0}"' -f $modelPath), '--mmproj', ('"{0}"' -f $projectorPath),
            '--alias', 'PaddleOCR-VL-1.8-0.9B', '--n-gpu-layers', '99',
            '--host', '127.0.0.1', '--port', '8118', '--ctx-size', '16384', '--parallel', '1')
        $llamaProcess = Start-Process -FilePath $llamaPath -ArgumentList $llamaArgs -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $runtimePath 'llama.stdout.log') `
            -RedirectStandardError (Join-Path $runtimePath 'llama.stderr.log') -PassThru
        $ready = $false
        for ($attempt = 0; $attempt -lt 120; $attempt++) {
            if ($llamaProcess.HasExited) { throw 'llama.cpp exited. See runtime\llama.stderr.log.' }
            try {
                $health = Invoke-RestMethod 'http://127.0.0.1:8118/health' -TimeoutSec 2
                if ($health.status -eq 'ok') { $ready = $true; break }
            } catch {}
            Start-Sleep -Seconds 1
        }
        if (-not $ready) { throw 'llama.cpp startup timed out.' }
    }
    $mcpArgs = @('-m', 'paddleocr_mcp', '--model', 'PaddleOCR-VL-1.8',
        '--ppocr_source', 'local', '--device', 'cpu',
        '--pipeline_config', (Join-Path $PSScriptRoot 'pipeline.yaml'))
    if ($Http) { $mcpArgs += @('--http', '--host', '127.0.0.1', '--port', '8119') }
    & $pythonPath @mcpArgs
    if ($LASTEXITCODE -ne 0) { throw "Official MCP exited with code $LASTEXITCODE." }
} finally {
    if ($llamaProcess -and -not $llamaProcess.HasExited) { $llamaProcess.Kill() }
    $env:USERPROFILE = $originalProfile
}
