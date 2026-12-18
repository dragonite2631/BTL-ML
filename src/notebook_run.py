"""Execute the report notebooks in place with the current Python environment.

    python -m src.notebook_run 5        # one notebook
    python -m src.notebook_run all      # whole pipeline in dependency order

Order matters on a fresh checkout: cleaning (2) and splitting (4) must exist
before EDA (1) and feature checks (3) can read the train split.
"""

import argparse
from pathlib import Path
import sys

from jupyter_client import KernelManager
from nbclient import NotebookClient
import nbformat

ROOT = Path(__file__).resolve().parents[1]
STAGES = {
    "1": "1_data_exploration.ipynb",
    "2": "2_data_preprocessing.ipynb",
    "3": "3_feature_engineering.ipynb",
    "4": "4_train_test_split.ipynb",
    "5": "5_model_training.ipynb",
    "6": "6_model_evaluation.ipynb",
    "7": "7_model_interpretation.ipynb",
    "8": "8_improvement_loop.ipynb",
}
PIPELINE = ["2", "4", "1", "3", "5", "6", "7", "8"]
TIMEOUT = {"5": 7200, "8": 7200, "7": 1800}


def run_notebook(number):
    path = ROOT / "notebooks" / STAGES[number]
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    kernel = KernelManager(kernel_name="python3", ip="127.0.0.1")
    kernel.kernel_spec.argv[0] = sys.executable
    runner = NotebookClient(notebook, km=kernel, timeout=TIMEOUT.get(number, 360),
                            resources={"metadata": {"path": str(ROOT)}})
    runner.execute(cleanup_kc=True)
    nbformat.write(notebook, path)
    print(f"OK: {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebook", choices=[*STAGES, "all"])
    choice = parser.parse_args().notebook
    for stage in PIPELINE if choice == "all" else [choice]:
        run_notebook(stage)
