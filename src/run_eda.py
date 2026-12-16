"""Kaggle CPU script entry point for the Polars EDA."""

import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    roots = [
        p.parents[2]
        for p in Path("/kaggle/input").rglob("src/EDA/EDA_polars_kaggle.ipynb")
        if (p.parents[2] / "bootcamp_w1_2027/public_dataset/history.parquet").is_file()
    ]
    if len(roots) != 1:
        raise RuntimeError(f"Expected one Avito project, found {roots}")
    root = roots[0]
    out = Path("/kaggle/working")
    os.environ["POLARS_MAX_THREADS"] = "3"
    notebook = nbformat.read(root / "src/EDA/EDA_polars_kaggle.ipynb", as_version=4)
    client = NotebookClient(notebook, kernel_name="python3", timeout=1800)

    def progress(cell, cell_index, **kwargs):
        print(f"Executing cell {cell_index + 1}", flush=True)

    client.on_cell_start = progress
    try:
        client.execute(cwd=str(out))
    finally:
        nbformat.write(notebook, out / "EDA_polars.executed.ipynb")
    from nbconvert import HTMLExporter

    html, _ = HTMLExporter().from_notebook_node(notebook)
    (out / "EDA_polars.html").write_text(html, encoding="utf-8")
    print("EDA completed and reference checks passed.")


if __name__ == "__main__":
    main()
