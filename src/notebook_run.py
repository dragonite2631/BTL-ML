"""Execute and save a preparation notebook with the selected Python environment."""

import argparse
from pathlib import Path
import sys

from jupyter_client import KernelManager
from nbclient import NotebookClient
import nbformat

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "00": "00_setup_check.ipynb",
    "00b": "00b_dev_pilot.ipynb",
    "01": "01_data_audit.ipynb",
    "02": "02_split_lock.ipynb",
    "03": "03_eda_dev.ipynb",
    "04": "04_ml_linear_prob_knn.ipynb",
    "05": "05_ml_tree_svm_xgb.ipynb",
    "08": "08_e4_stacking.ipynb",
    "08b": "08b_dev_error_analysis.ipynb",
    "08c": "08c_xgb_shap_dev.ipynb",
    "09": "09_e5_mlp.ipynb",
}


STAGES = {
    "1": "1_data_exploration.ipynb",
    "2": "2_data_preprocessing.ipynb",
    "3": "3_feature_engineering.ipynb",
    "4": "4_train_test_split.ipynb",
    "5": "5_model_training.ipynb",
    "6": "6_model_evaluation.ipynb",
}
NOTEBOOKS = {**STAGES, **{key: "experiments/" + name for key, name in EXPERIMENTS.items()}}


def run_notebook(number):
    path = ROOT / "notebooks" / NOTEBOOKS[number]
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    kernel = KernelManager(kernel_name="python3", ip="127.0.0.1")
    kernel.kernel_spec.argv[0] = sys.executable
    timeout = 7200 if number in ("5", "09") else (1800 if number in ("04", "05", "08") else 360)
    runner = NotebookClient(notebook, km=kernel, timeout=timeout, resources={"metadata": {"path": str(ROOT)}})
    runner.execute(cleanup_kc=True)
    nbformat.write(notebook, path)
    print(f"OK: {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", choices=NOTEBOOKS)
    run_notebook(parser.parse_args().notebook)
