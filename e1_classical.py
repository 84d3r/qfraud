"""E1 - Classical baselines.

Settings
  matched-select : 4 selected features, balanced 400-row training set
                   (exactly what the quantum models get) -> fair comparison
  matched-pca    : same, but 4 PCA components (justifies the reduction method)
  full-4         : 4 selected features, whole training set with class weights
  full-30        : all 30 features, whole training set ("real-world ceiling")
All are tested on the same untouched, imbalanced test set.
"""
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from common import (K_MAIN, METRIC_COLS, N_TRAIN, QUICK, SEEDS, Results,
                    balanced_subsample, load_split, log, metrics,
                    reduce_features)

COLS = ["setting", "model", "seed", "k", "n_train", "params",
        "train_s", "predict_s"] + METRIC_COLS


def models_small(seed):
    svm = GridSearchCV(SVC(kernel="rbf"),
                       {"C": [0.1, 1, 10, 100, 1000], "gamma": ["scale", 0.01, 0.1, 1]},
                       scoring="average_precision",
                       cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    return {
        "LogReg": LogisticRegression(max_iter=2000),
        "SVM-RBF": svm,
        "RandomForest": RandomForestClassifier(300, random_state=seed, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                                 random_state=seed, n_jobs=-1, verbosity=0),
        "MLP": MLPClassifier((16, 8), max_iter=3000, random_state=seed),
    }


def models_full(seed, pos_weight):
    return {
        "LogReg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(300, random_state=seed, n_jobs=-1,
                                               class_weight="balanced_subsample",
                                               min_samples_leaf=2),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                                 scale_pos_weight=pos_weight, random_state=seed,
                                 n_jobs=-1, verbosity=0),
    }


def score(model, X):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1], 0.5
        except AttributeError:   # SVC without probability=True
            pass
    return model.decision_function(X), 0.0


def run(res, setting, seed, name, model, Xa, ya, Xb, yb, k):
    if res.has(setting=setting, model=name, seed=seed):
        return
    t = time.time(); model.fit(Xa, ya); tr = time.time() - t
    t = time.time(); s, thr = score(model, Xb); pr = time.time() - t
    params = getattr(model, "best_params_", "")
    m = metrics(yb, s, thr)
    res.add({"setting": setting, "model": name, "seed": seed, "k": k,
             "n_train": len(ya), "params": str(params), "train_s": tr,
             "predict_s": pr, **m})
    log(f"{setting:15s} {name:12s} seed={seed} PR-AUC={m['pr_auc']:.3f} "
        f"ROC-AUC={m['roc_auc']:.3f} R@1%FPR={m['recall_at_1pct_fpr']:.3f} ({tr:.1f}s)")


def main():
    res = Results("e1_classical", COLS, ["setting", "model", "seed"])
    Xtr, Xte, ytr, yte, _ = load_split()
    pos_weight = float((ytr == 0).sum() / (ytr == 1).sum())
    for seed in SEEDS:
        idx = balanced_subsample(ytr, N_TRAIN, seed)
        for setting, method in (("matched-select", "select"), ("matched-pca", "pca")):
            A, B, _ = reduce_features(K_MAIN, method)
            for name, mdl in models_small(seed).items():
                run(res, setting, seed, name, mdl, A[idx], ytr[idx], B, yte, K_MAIN)
        for setting, k in (("full-4", K_MAIN), ("full-30", None)):
            A, B, _ = reduce_features(k, "select")
            Xa, ya = (A[:20000], ytr[:20000]) if QUICK else (A, ytr)
            for name, mdl in models_full(seed, pos_weight).items():
                run(res, setting, seed, name, mdl, Xa, ya, B, yte, k or 30)


if __name__ == "__main__":
    main()
