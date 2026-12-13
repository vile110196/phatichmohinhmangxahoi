[CmdletBinding()]
param(
    [string]$PythonExecutable = 'python'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Invoke-PythonStep {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python exited with code $LASTEXITCODE. Check the command output above."
    }
}

Invoke-PythonStep $PythonExecutable @('-c', "import struct, sys; assert sys.version_info[:2] == (3, 11) and struct.calcsize('P') == 8, 'Python 3.11 x64 is required'; print(sys.executable, sys.version)")
Invoke-PythonStep $PythonExecutable @('-m', 'venv', '.venv')
Invoke-PythonStep $PythonExecutable @('-m', 'venv', '.venv-gpu')
$localPython = (Resolve-Path '.venv/Scripts/python.exe').Path
$gpuPython = (Resolve-Path '.venv-gpu/Scripts/python.exe').Path
$localPrefix = (Resolve-Path '.venv').Path

Invoke-PythonStep $localPython @('-m', 'pip', 'install', 'torch==2.10.0+cpu', '--index-url', 'https://download.pytorch.org/whl/cpu')
Invoke-PythonStep $gpuPython @('-m', 'pip', 'install', 'torch==2.10.0+cu126', '--index-url', 'https://download.pytorch.org/whl/cu126')
foreach ($interpreter in @($localPython, $gpuPython)) {
    Invoke-PythonStep $interpreter @('-m', 'pip', 'install', '-r', 'requirements.txt')
    Invoke-PythonStep $interpreter @('-m', 'pip', 'check')
}

Invoke-PythonStep $localPython @('-m', 'ipykernel', 'install', '--prefix', $localPrefix, '--name', 'taobao-local', '--display-name', 'Python (Taobao local)')
Invoke-PythonStep $gpuPython @('-m', 'ipykernel', 'install', '--prefix', $localPrefix, '--name', 'taobao-gpu', '--display-name', 'Python (Taobao GPU)')

Invoke-PythonStep $gpuPython @('-X', 'utf8', '-c', "from pathlib import Path; import gpu_bootstrap, torch, torch_geometric; from experiments.cuda_runtime import CudaModule; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); assert torch.ones(1, device='cuda').item() == 1; CudaModule(Path('experiments/fused_tgn_kernels.cu').read_text(encoding='utf-8'), 16, 5); print('CUDA and NVRTC: OK')")
Invoke-PythonStep $localPython @('-m', 'jupyter', 'kernelspec', 'list')
