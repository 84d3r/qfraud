"""E2 - Quantum kernel SVM (QSVM), exact statevector simulation.

4 qubits (4 selected features), balanced 400-row training set, 10 seeds,
tested on the full imbalanced test set. Configurations:
  Z  r1            product-state encoding, no entanglement (control)
  ZZ r1 linear     entangling ZZ feature map, 1 repetition
  ZZ r2 linear     2 repetitions
  ZZ r2 full       all-to-all entanglement
  ZZ r2 linear a=0.5 / 0.25 / 0.1   feature scaling ("kernel bandwidth")
The kernel is K(x,y)=|<phi(x)|phi(y)>|^2, identical to Qiskit's
FidelityStatevectorKernel (checked at start-up).
"""
import time

import numpy as np

from common import (K_MAIN, METRIC_COLS, N_TRAIN, SEEDS, Results,
                    balanced_subsample, check_kernel_against_qiskit,
                    config_name, decision_in_chunks, feature_map,
                    fidelity_kernel, fit_precomputed_svc, load_split, log,
                    metrics, reduce_features, statevectors, tune_alpha)

CONFIGS = [
    {"kind": "Z", "reps": 1, "entanglement": "none", "alpha": 1.0},
    {"kind": "ZZ", "reps": 1, "entanglement": "linear", "alpha": 1.0},
    {"kind": "ZZ", "reps": 2, "entanglement": "linear", "alpha": 1.0},
    {"kind": "ZZ", "reps": 2, "entanglement": "full", "alpha": 1.0},
    {"kind": "ZZ", "reps": 2, "entanglement": "linear", "alpha": 0.5},
    {"kind": "ZZ", "reps": 2, "entanglement": "linear", "alpha": 0.25},
    {"kind": "ZZ", "reps": 2, "entanglement": "linear", "alpha": 0.1},
]
COLS = ["config", "kind", "reps", "entanglement", "alpha", "seed", "k",
        "n_train", "C", "cv_pr_auc", "circuit_depth", "kernel_offdiag_mean",
        "kernel_offdiag_std", "test_states_s", "train_s", "predict_s"] + METRIC_COLS


def main():
    res = Results("e2_qsvm", COLS, ["config", "seed"])
    _, _, ytr, yte, _ = load_split()
    A, B, _ = reduce_features(K_MAIN, "select")
    for cfg in CONFIGS:
        name = config_name(cfg)
        if all(res.has(config=name, seed=s) for s in SEEDS):
            continue
        fm = feature_map(cfg["kind"], K_MAIN, cfg["reps"], cfg["entanglement"])
        check_kernel_against_qiskit(fm, A, cfg["alpha"])
        depth = fm.decompose().depth()
        log(f"{name}: computing {len(B)} test statevectors ...")
        t = time.time(); S_test = statevectors(fm, B, cfg["alpha"], name)
        t_states = time.time() - t
        for seed in SEEDS:
            if res.has(config=name, seed=seed):
                continue
            idx = balanced_subsample(ytr, N_TRAIN, seed)
            t = time.time()
            S_tr = statevectors(fm, A[idx], cfg["alpha"])
            K = fidelity_kernel(S_tr, S_tr)
            svc, C = fit_precomputed_svc(K, ytr[idx], seed)
            tr = time.time() - t
            t = time.time(); s = decision_in_chunks(svc, S_test, S_tr); pr = time.time() - t
            mask = ~np.eye(len(K), dtype=bool)
            m = metrics(yte, s, 0.0)
            res.add({"config": name, **cfg, "seed": seed, "k": K_MAIN,
                     "n_train": len(idx), "C": C, "cv_pr_auc": svc.cv_score_,
                     "circuit_depth": depth,
                     "kernel_offdiag_mean": float(K[mask].mean()),
                     "kernel_offdiag_std": float(K[mask].std()),
                     "test_states_s": t_states, "train_s": tr, "predict_s": pr, **m})
            log(f"{name:22s} seed={seed} C={C} PR-AUC={m['pr_auc']:.3f} "
                f"ROC-AUC={m['roc_auc']:.3f} R@1%FPR={m['recall_at_1pct_fpr']:.3f}")

    # ZZ map with alpha chosen per seed by CV on the training set only
    name = "ZZ-r2-linear-aCV"
    fm = feature_map("ZZ", K_MAIN, 2, "linear")
    depth = fm.decompose().depth()
    test_cache = {}
    for seed in SEEDS:
        if res.has(config=name, seed=seed):
            continue
        idx = balanced_subsample(ytr, N_TRAIN, seed)
        t = time.time()
        cv, a, svc, C, S_tr = tune_alpha(fm, A[idx], ytr[idx], seed)
        tr = time.time() - t
        if a not in test_cache:
            log(f"{name}: computing test statevectors for alpha={a} ...")
            test_cache[a] = statevectors(fm, B, a, name)
        t = time.time(); s = decision_in_chunks(svc, test_cache[a], S_tr); pr = time.time() - t
        K = fidelity_kernel(S_tr, S_tr)
        mask = ~np.eye(len(K), dtype=bool)
        m = metrics(yte, s, 0.0)
        res.add({"config": name, "kind": "ZZ", "reps": 2, "entanglement": "linear",
                 "alpha": a, "seed": seed, "k": K_MAIN, "n_train": len(idx), "C": C,
                 "cv_pr_auc": cv, "circuit_depth": depth,
                 "kernel_offdiag_mean": float(K[mask].mean()),
                 "kernel_offdiag_std": float(K[mask].std()),
                 "test_states_s": "", "train_s": tr, "predict_s": pr, **m})
        log(f"{name:22s} seed={seed} alpha={a} C={C} PR-AUC={m['pr_auc']:.3f}")


if __name__ == "__main__":
    main()
