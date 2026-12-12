"""Execute both notebooks with the current Python environment and save outputs."""
import os
from pathlib import Path
import sys

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for variable, directory in (("IPYTHONDIR", "ipython"), ("JUPYTER_RUNTIME_DIR", "jupyter_runtime")):
    path = ROOT / ".venv" / directory
    path.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(path)
for name in ("final.ipynb", "Demo.ipynb"):
    notebook = nbformat.read(ROOT / name, as_version=4)
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client = NotebookClient(notebook, km=manager, timeout=180, resources={"metadata": {"path": str(ROOT)}})
    try:
        client.execute()
        for cell in notebook.cells:
            if cell.cell_type == "code" and cell.source.startswith("%pip"):
                cell.outputs = []
        nbformat.write(notebook, ROOT / name)
        print(f"Executed {name} successfully", flush=True)
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
