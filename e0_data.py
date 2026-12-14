"""E0 - Dataset profile and machine details (for the methodology chapter).

Outputs results/e0_dataset.json and results/system_info.json.
"""
import os
import platform
import sys
from importlib import metadata

import numpy as np

from common import load_split, log, reduce_features, save_json


def system_info():
    info = {"python": sys.version.split()[0], "os": platform.platform(),
            "processor": platform.processor(), "logical_cpus": os.cpu_count()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    for pkg in ["qiskit", "qiskit-aer", "qiskit-machine-learning",
                "qiskit-ibm-runtime", "scikit-learn", "xgboost", "numpy",
                "pandas", "scipy"]:
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info[pkg] = None
    return info


def main():
    Xtr, Xte, ytr, yte, names = load_split()
    out = {
        "rows_total": int(len(ytr) + len(yte)),
        "features": len(names),
        "fraud_total": int(ytr.sum() + yte.sum()),
        "fraud_rate_pct": 100 * float((ytr.sum() + yte.sum()) / (len(ytr) + len(yte))),
        "train_rows": int(len(ytr)), "train_fraud": int(ytr.sum()),
        "test_rows": int(len(yte)), "test_fraud": int(yte.sum()),
        "reduction": {},
    }
    for k in (2, 4, 6, 8):
        _, _, sel = reduce_features(k, "select")
        _, _, pca = reduce_features(k, "pca")
        out["reduction"][k] = {"selected_features": sel["features"],
                               "f_scores": [round(f, 1) for f in sel["f_scores"]],
                               "pca_explained_variance": round(pca["explained_variance"], 4)}
    save_json("e0_dataset.json", out)
    save_json("system_info.json", system_info())
    log(f"rows={out['rows_total']} fraud={out['fraud_total']} "
        f"({out['fraud_rate_pct']:.3f}%)  train fraud={out['train_fraud']} "
        f"test fraud={out['test_fraud']}")
    log("top-4 features:", out["reduction"][4]["selected_features"])


if __name__ == "__main__":
    main()
