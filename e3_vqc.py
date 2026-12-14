"""E3 - Variational quantum classifier (VQC), exact simulation.

4 qubits, balanced 400-row training set, 10 seeds, COBYLA optimiser,
cross-entropy loss (Qiskit Machine Learning's VQC). Configurations:
  Z  map + RealAmplitudes reps 2   (no entanglement in the encoding)
  ZZ map + RealAmplitudes reps 1 / 2 / 3   (ansatz depth)
Loss curves are saved to results/e3_loss_curves.json.
"""
import time

import numpy as np

from common import (K_MAIN, METRIC_COLS, N_TRAIN, QUICK, SEEDS, Results,
                    balanced_subsample, feature_map, load_json, load_split,
                    log, metrics, reduce_features, save_json)

CONFIGS = [
    {"fm": "Z", "fm_reps": 1, "ansatz_reps": 2},
    {"fm": "ZZ", "fm_reps": 1, "ansatz_reps": 1},
    {"fm": "ZZ", "fm_reps": 1, "ansatz_reps": 2},
    {"fm": "ZZ", "fm_reps": 1, "ansatz_reps": 3},
]
MAXITER = 20 if QUICK else 300
COLS = ["config", "fm", "fm_reps", "ansatz_reps", "seed", "k", "n_train",
        "n_params", "circuit_depth", "iterations", "final_loss",
        "train_accuracy", "train_s", "predict_s"] + METRIC_COLS


def build_vqc(cfg, seed, curve):
    from qiskit.circuit.library import real_amplitudes
    from qiskit_machine_learning.algorithms import VQC
    from qiskit_machine_learning.optimizers import COBYLA
    from qiskit_machine_learning.utils import algorithm_globals
    algorithm_globals.random_seed = seed
    fm = feature_map(cfg["fm"], K_MAIN, cfg["fm_reps"], "linear")
    ans = real_amplitudes(K_MAIN, reps=cfg["ansatz_reps"])
    init = np.random.default_rng(seed).uniform(-np.pi, np.pi, ans.num_parameters)
    vqc = VQC(feature_map=fm, ansatz=ans, optimizer=COBYLA(maxiter=MAXITER),
              initial_point=init, callback=lambda w, v: curve.append(float(v)))
    depth = fm.compose(ans).decompose().depth()
    return vqc, ans.num_parameters, depth


def predict_proba_batched(vqc, X, batch=5000):
    return np.concatenate([vqc.predict_proba(X[i:i + batch])[:, 1]
                           for i in range(0, len(X), batch)])


def config_name(c):
    return f"{c['fm']}-r{c['fm_reps']}_RA-r{c['ansatz_reps']}"


def main():
    res = Results("e3_vqc", COLS, ["config", "seed"])
    curves = load_json("e3_loss_curves.json", {})
    _, _, ytr, yte, _ = load_split()
    A, B, _ = reduce_features(K_MAIN, "select")
    for cfg in CONFIGS:
        name = config_name(cfg)
        for seed in SEEDS:
            if res.has(config=name, seed=seed):
                continue
            idx = balanced_subsample(ytr, N_TRAIN, seed)
            curve = []
            vqc, npar, depth = build_vqc(cfg, seed, curve)
            t = time.time(); vqc.fit(A[idx], ytr[idx]); tr = time.time() - t
            acc = vqc.score(A[idx], ytr[idx])
            # E5/E6 rebuild this model as plain circuits: confirm they agree
            from qcircuits import ideal_vqc_prob
            ref = vqc.predict_proba(B[:20])[:, 1]
            assert np.allclose(ref, ideal_vqc_prob(cfg, K_MAIN, B[:20], np.asarray(vqc.weights)),
                               atol=1e-8), "circuit rebuild does not match VQC"
            log(f"{name} seed={seed}: trained in {tr:.0f}s, scoring {len(B)} test rows ...")
            t = time.time(); p = predict_proba_batched(vqc, B); pr = time.time() - t
            m = metrics(yte, p, 0.5)
            res.add({"config": name, **cfg, "seed": seed, "k": K_MAIN,
                     "n_train": len(idx), "n_params": npar, "circuit_depth": depth,
                     "iterations": len(curve), "final_loss": curve[-1] if curve else "",
                     "train_accuracy": acc, "train_s": tr, "predict_s": pr, **m})
            curves[f"{name}_seed{seed}"] = curve
            save_json("e3_loss_curves.json", curves)
            np.save(__import__("common").RESULTS / f"e3_weights_{name}_seed{seed}.npy",
                    np.asarray(vqc.weights))
            log(f"{name:14s} seed={seed} PR-AUC={m['pr_auc']:.3f} "
                f"ROC-AUC={m['roc_auc']:.3f} R@1%FPR={m['recall_at_1pct_fpr']:.3f} "
                f"loss={curve[-1]:.3f}")


if __name__ == "__main__":
    main()
