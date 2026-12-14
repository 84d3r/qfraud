"""E4 - Scaling with qubits and training size, and kernel concentration.

Part A: qubits/features k in {2,4,6,8} x balanced training size
        n in {100,200,400,600} x 3 seeds, for the best QSVM configuration
        from E2 and for SVM-RBF and logistic regression on the same data.
Part B: kernel concentration - spread of off-diagonal kernel values as the
        number of qubits grows (k = 2..12), for the ZZ map at alpha=1 and
        for the best E2 configuration. Values bunching together means the
        kernel can no longer tell samples apart.
"""
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

from common import (METRIC_COLS, QUICK, Results, balanced_subsample,
                    best_qsvm_config, config_name, decision_in_chunks,
                    feature_map, fidelity_kernel, fit_precomputed_svc,
                    load_split, log, metrics, reduce_features, statevectors, tune_alpha)

KS = [2, 4] if QUICK else [2, 4, 6, 8]
NS = [100, 200] if QUICK else [100, 200, 400, 600]
SEEDS = [0] if QUICK else [0, 1, 2]
CONC_KS = [2, 4, 6] if QUICK else [2, 4, 6, 8, 10, 12]
COLS = ["model", "config", "k", "n_train", "seed", "train_s", "predict_s"] + METRIC_COLS
CCOLS = ["config", "k", "n_train", "offdiag_mean", "offdiag_std", "offdiag_var"]


def main():
    best = best_qsvm_config()
    bname = config_name(best)
    log("best QSVM configuration from E2:", bname)
    res = Results("e4_scaling", COLS, ["model", "k", "n_train", "seed"])
    _, _, ytr, yte, _ = load_split()

    # ---------------- Part A
    for k in KS:
        A, B, _ = reduce_features(k, "select")
        fm = feature_map(best["kind"], k, best["reps"], best["entanglement"])
        S_test = {}                     # test statevectors, one set per alpha
        for n in NS:
            for seed in SEEDS:
                idx = balanced_subsample(ytr, n, seed)
                Xa, ya = A[idx], ytr[idx]
                if not res.has(model="QSVM", k=k, n_train=n, seed=seed):
                    t = time.time()
                    cv, a, svc, _, S_tr = tune_alpha(fm, Xa, ya, seed)
                    tr = time.time() - t
                    if a not in S_test:
                        log(f"k={k}: computing test statevectors for alpha={a} ...")
                        S_test[a] = statevectors(fm, B, a, f"k={k}")
                    t = time.time(); s = decision_in_chunks(svc, S_test[a], S_tr); pr = time.time() - t
                    m = metrics(yte, s, 0.0)
                    cname = f"{best['kind']}-r{best['reps']}-{best['entanglement']}-a{a}"
                    res.add({"model": "QSVM", "config": cname, "k": k, "n_train": n,
                             "seed": seed, "train_s": tr, "predict_s": pr, **m})
                    log(f"QSVM    k={k} n={n} seed={seed} PR-AUC={m['pr_auc']:.3f}")
                for name in ("SVM-RBF", "LogReg"):
                    if res.has(model=name, k=k, n_train=n, seed=seed):
                        continue
                    if name == "SVM-RBF":
                        mdl = GridSearchCV(SVC(kernel="rbf"),
                                           {"C": [0.1, 1, 10, 100, 1000],
                                            "gamma": ["scale", 0.01, 0.1, 1]},
                                           scoring="average_precision",
                                           cv=StratifiedKFold(5, shuffle=True,
                                                              random_state=seed))
                    else:
                        mdl = LogisticRegression(max_iter=2000)
                    t = time.time(); mdl.fit(Xa, ya); tr = time.time() - t
                    t = time.time()
                    s, thr = ((mdl.decision_function(B), 0.0) if name == "SVM-RBF"
                              else (mdl.predict_proba(B)[:, 1], 0.5))
                    pr = time.time() - t
                    m = metrics(yte, s, thr)
                    res.add({"model": name, "config": "", "k": k, "n_train": n,
                             "seed": seed, "train_s": tr, "predict_s": pr, **m})
                    log(f"{name:7s} k={k} n={n} seed={seed} PR-AUC={m['pr_auc']:.3f}")

    # ---------------- Part B: kernel concentration
    conc = Results("e4_concentration", CCOLS, ["config", "k"])
    zz1 = {"kind": "ZZ", "reps": 2, "entanglement": "linear", "alpha": 1.0}
    for cfg in ({**zz1}, best):
        name = config_name(cfg)
        for k in CONC_KS:
            if conc.has(config=name, k=k):
                continue
            A, _, _ = reduce_features(k, "select")
            idx = balanced_subsample(ytr, 400, 0)
            fm = feature_map(cfg["kind"], k, cfg["reps"], cfg["entanglement"])
            S = statevectors(fm, A[idx], cfg["alpha"])
            K = fidelity_kernel(S, S)
            off = K[~np.eye(len(K), dtype=bool)]
            conc.add({"config": name, "k": k, "n_train": len(idx),
                      "offdiag_mean": float(off.mean()), "offdiag_std": float(off.std()),
                      "offdiag_var": float(off.var())})
            log(f"concentration {name} k={k}: mean={off.mean():.4f} std={off.std():.4f}")


if __name__ == "__main__":
    main()
