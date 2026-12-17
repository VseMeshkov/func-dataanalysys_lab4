"""Execute the report in a new Python kernel without modifying user Jupyter settings."""

import json
import os
import sys
import tempfile
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix="lab4-jupyter-") as tmp:
    for name in ("CONFIG", "DATA", "RUNTIME"):
        os.environ[f"JUPYTER_{name}_DIR"] = str(Path(tmp) / name.lower())
    kernel = Path(os.environ["JUPYTER_DATA_DIR"]) / "kernels/python3"
    kernel.mkdir(parents=True)
    (kernel / "kernel.json").write_text(
        json.dumps(
            dict(
                argv=[
                    sys.executable,
                    "-m",
                    "ipykernel_launcher",
                    "-f",
                    "{connection_file}",
                ],
                display_name="Python 3",
                language="python",
            )
        )
    )
    path = root / "notebooks" / "research.ipynb"
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(
        notebook,
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
    ).execute()
    nbformat.write(notebook, path)
    print("Executed", sum(c.cell_type == "code" for c in notebook.cells), "cells")
