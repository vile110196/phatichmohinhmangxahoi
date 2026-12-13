"""Load an app-local Microsoft runtime for the isolated CUDA environment."""
from pathlib import Path
import os
import sys

_handles = []


def prepare():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cache=Path(__file__).resolve().parent/'.local/cuda_cache'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('CUDA_CACHE_PATH',str(cache))
    if os.name != "nt":
        return
    folder = Path(sys.prefix) / "native_runtime"
    library = folder / "msvcp140.dll"
    if library.exists() and not _handles:
        import ctypes
        _handles.append(os.add_dll_directory(str(folder)))
        _handles.append(ctypes.WinDLL(str(library)))


prepare()
