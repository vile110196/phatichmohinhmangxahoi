"""Execute the local EDA notebook and save outputs after every cell."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['JUPYTER_PATH'] = str(ROOT / '.venv/share/jupyter')
os.environ['JUPYTER_RUNTIME_DIR'] = str(ROOT / '.local/jupyter-runtime')
os.environ['IPYTHONDIR'] = str(ROOT / '.local/ipython')

import nbformat
from nbclient import NotebookClient

path = ROOT / '02_Notebook_EDA.local.ipynb'
notebook = nbformat.read(path, as_version=4)
notebook.metadata.kernelspec = {
    'name': 'taobao-local', 'display_name': 'Python (Taobao local)', 'language': 'python'
}
client = NotebookClient(notebook, timeout=3600, kernel_name='taobao-local', resources={'metadata': {'path': str(ROOT)}})
try:
    with client.setup_kernel():
        for index, cell in enumerate(notebook.cells):
            print(f'Running cell {index + 1}/{len(notebook.cells)}', flush=True)
            client.execute_cell(cell, index)
            nbformat.write(notebook, path)
            print(f'Completed cell {index + 1}', flush=True)
finally:
    nbformat.write(notebook, path)
print('ALL EDA CELLS COMPLETED', flush=True)
