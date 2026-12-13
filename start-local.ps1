$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$localPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $localPython -PathType Leaf)) {
    throw 'Run setup-windows.ps1 before starting JupyterLab.'
}
if (-not $env:TAOBAO_GPU_PYTHON) {
    $env:TAOBAO_GPU_PYTHON = Join-Path $PSScriptRoot '.venv-gpu\Scripts\python.exe'
}
if (-not $env:KAGGLEHUB_CACHE) {
    $env:KAGGLEHUB_CACHE = Join-Path $PSScriptRoot 'data\kaggle-cache'
}
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:JUPYTER_PATH = Join-Path $PSScriptRoot '.venv\share\jupyter'
$env:JUPYTER_CONFIG_DIR = Join-Path $PSScriptRoot '.local\jupyter-config'
$env:JUPYTER_DATA_DIR = Join-Path $PSScriptRoot '.local\jupyter-data'
$env:JUPYTER_RUNTIME_DIR = Join-Path $PSScriptRoot '.local\jupyter-runtime'
$env:IPYTHONDIR = Join-Path $PSScriptRoot '.local\ipython'
& $localPython -m jupyterlab --no-browser --ServerApp.ip=127.0.0.1 --ServerApp.port=8888 --ServerApp.port_retries=10
