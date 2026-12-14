"""Shared helpers for the quantum fraud-detection experiments.

Every experiment uses the same fixed 70/30 stratified train/test split
(SPLIT_SEED), the same feature reduction and the same metrics, so results
from different scripts can be compared directly.
"""
import csv
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.decomposition import PCA
from sklearn.metrics import (average_precision_score, f1_score,
                             matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("QF_DATA", ROOT / "data" / "creditcard.csv"))
QUICK = os.environ.get("QF_QUICK") == "1"
RESULTS = ROOT / ("results_quick" if QUICK else "results")
RESULTS.mkdir(exist_ok=True)

SPLIT_SEED = 42
SEEDS = [0] if QUICK else list(range(10))   # 10 seeds so paired tests have enough power
N_TRAIN = 400          # balanced training-set size used by the main comparison
K_MAIN = 4             # number of features = number of qubits in the main comparison


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------- data
_SPLIT = None


def load_split():
    """Return Xtr, Xte, ytr, yte, feature_names (cached)."""
    global _SPLIT
    if _SPLIT is not None:
        return _SPLIT
    if not DATA.exists():
        raise SystemExit(f"Dataset not found: {DATA}\n"
                         "Download creditcard.csv (Kaggle: mlg-ulb/creditcardfraud) "
                         "into the data folder. See README.md.")
    df = pd.read_csv(DATA)
    y = df["Class"].astype(int).to_numpy()
    Xdf = df.drop(columns=["Class"]).copy()
    Xdf["Amount"] = np.log1p(Xdf["Amount"])          # heavy-tailed amount
    names = list(Xdf.columns)
    X = Xdf.to_numpy(dtype=float)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SPLIT_SEED)
    if QUICK:  # small test set for smoke tests: all frauds + 3000 legitimate
        rng = np.random.default_rng(0)
        keep = np.concatenate([np.where(yte == 1)[0],
                               rng.choice(np.where(yte == 0)[0], 3000, replace=False)])
        Xte, yte = Xte[keep], yte[keep]
    _SPLIT = (Xtr, Xte, ytr, yte, names)
    return _SPLIT


_REDUCED = {}


def reduce_features(k, method="select"):
    """Standardise, reduce to k features, and map each feature to [0, pi].

    method='select': keep the k features with the highest ANOVA F-score on
    the training set (supervised; keeps the fraud signal).
    method='pca'   : first k principal components (unsupervised).
    k=None keeps all 30 features (standardised only, no angle mapping).
    Scaling is fitted on the training set only; the 0.5th/99.5th training
    percentiles map to 0 and pi, and values beyond them are clipped.
    """
    key = (k, method)
    if key in _REDUCED:
        return _REDUCED[key]
    Xtr, Xte, ytr, yte, names = load_split()
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    info = {"k": k, "method": method}
    if k is None:
        _REDUCED[key] = (A, B, info)
        return _REDUCED[key]
    if method == "pca":
        p = PCA(n_components=k, random_state=SPLIT_SEED).fit(A)
        A, B = p.transform(A), p.transform(B)
        info["explained_variance"] = float(p.explained_variance_ratio_.sum())
    elif method == "select":
        F, _ = f_classif(A, ytr)
        idx = np.argsort(F)[::-1][:k]
        A, B = A[:, idx], B[:, idx]
        info["features"] = [names[i] for i in idx]
        info["f_scores"] = [float(F[i]) for i in idx]
    else:
        raise ValueError(method)
    lo, hi = np.percentile(A, 0.5, axis=0), np.percentile(A, 99.5, axis=0)
    to_angle = lambda M: np.pi * (np.clip(M, lo, hi) - lo) / (hi - lo)
    _REDUCED[key] = (to_angle(A), to_angle(B), info)
    return _REDUCED[key]


def balanced_subsample(ytr, n, seed):
    """Indices of n training rows, half fraud and half legitimate."""
    rng = np.random.default_rng(seed)
    fraud, legit = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
    h = n // 2
    if h > len(fraud):
        raise ValueError(f"only {len(fraud)} frauds in training set, asked for {h}")
    idx = np.concatenate([rng.choice(fraud, h, replace=False),
                          rng.choice(legit, h, replace=False)])
    rng.shuffle(idx)
    return idx


def balanced_test_subset(yte, n, seed):
    """n test rows, half fraud and half legitimate (for noise/hardware runs)."""
    return balanced_subsample(yte, n, 1000 + seed)


# -------------------------------------------------------------- metrics
def metrics(y, score, threshold):
    """Threshold-free metrics plus metrics at a fixed decision threshold."""
    score = np.asarray(score, dtype=float)
    pred = (score >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y, score)
    return {
        "pr_auc": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score),
        "recall_at_1pct_fpr": float(tpr[fpr <= 0.01].max()),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "n_test": int(len(y)),
        "n_test_fraud": int(y.sum()),
    }


METRIC_COLS = ["pr_auc", "roc_auc", "recall_at_1pct_fpr", "precision",
               "recall", "f1", "mcc", "n_test", "n_test_fraud"]


# -------------------------------------------------------------- results
class Results:
    """Append-only CSV writer that lets an interrupted run resume."""

    def __init__(self, name, columns, keys):
        self.path = RESULTS / f"{name}.csv"
        self.columns, self.keys = columns, keys
        self.done = set()
        if self.path.exists():
            for r in csv.DictReader(open(self.path, newline="")):
                self.done.add(tuple(r[k] for k in keys))

    def _key(self, d):
        return tuple(str(d[k]) for k in self.keys)

    def has(self, **kw):
        return self._key(kw) in self.done

    def add(self, row):
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.columns, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v)
                        for k, v in row.items()})
        self.done.add(self._key(row))


def save_json(name, obj):
    with open(RESULTS / name, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(name, default=None):
    p = RESULTS / name
    return json.load(open(p)) if p.exists() else default


# --------------------------------------------------- quantum feature maps
def feature_map(kind, k, reps=1, entanglement="linear"):
    from qiskit.circuit.library import z_feature_map, zz_feature_map
    if kind == "Z":
        return z_feature_map(k, reps=reps)
    if kind == "ZZ":
        return zz_feature_map(k, reps=reps, entanglement=entanglement)
    raise ValueError(kind)


def statevectors(fm, X, alpha=1.0, label=""):
    """Exact statevector |phi(alpha*x)> for every row of X."""
    from qiskit.quantum_info import Statevector
    out = np.empty((len(X), 2 ** fm.num_qubits), dtype=complex)
    t0 = time.time()
    for i, x in enumerate(X):
        out[i] = Statevector(fm.assign_parameters(alpha * x)).data
        if len(X) > 20000 and i and i % 20000 == 0:
            log(f"  statevectors {label}: {i}/{len(X)} ({time.time()-t0:.0f}s)")
    return out


def fidelity_kernel(SA, SB):
    """K_ij = |<phi(a_i)|phi(b_j)>|^2 (the fidelity quantum kernel)."""
    return np.abs(SA.conj() @ SB.T) ** 2


def check_kernel_against_qiskit(fm, X, alpha):
    """Confirm the cached-statevector kernel equals Qiskit's
    FidelityStatevectorKernel on a few samples."""
    from qiskit_machine_learning.kernels import FidelityStatevectorKernel
    Xs = alpha * X[:12]
    ref = FidelityStatevectorKernel(feature_map=fm).evaluate(Xs)
    S = statevectors(fm, X[:12], alpha)
    assert np.allclose(ref, fidelity_kernel(S, S), atol=1e-9), "kernel mismatch"


def fit_precomputed_svc(Ktr, ytr, seed, Cs=(0.01, 0.1, 1, 10, 100, 1000)):
    """SVC on a precomputed kernel; C chosen by 5-fold CV (PR-AUC).
    The CV score is stored on the model as cv_score_."""
    from sklearn.model_selection import GridSearchCV
    from sklearn.svm import SVC
    folds = min(5, int(np.bincount(ytr).min()))
    gs = GridSearchCV(SVC(kernel="precomputed"), {"C": list(Cs)},
                      scoring="average_precision",
                      cv=StratifiedKFold(folds, shuffle=True, random_state=seed))
    gs.fit(Ktr, ytr)
    model = gs.best_estimator_
    model.cv_score_ = gs.best_score_
    return model, gs.best_params_["C"]


ALPHAS = (1.0, 0.5, 0.25, 0.1, 0.05)


def tune_alpha(fm, Xa, ya, seed, alphas=ALPHAS):
    """Choose the feature scale alpha by cross-validated PR-AUC on the
    training data only. Returns (cv_score, alpha, model, C, train_states)."""
    best = None
    for a in alphas:
        S = statevectors(fm, Xa, a)
        svc, C = fit_precomputed_svc(fidelity_kernel(S, S), ya, seed)
        if best is None or svc.cv_score_ > best[0]:
            best = (svc.cv_score_, a, svc, C, S)
    return best


def decision_in_chunks(model, S_test, S_train, chunk=10000):
    """Decision scores without holding the whole test kernel in memory."""
    out = []
    for i in range(0, len(S_test), chunk):
        out.append(model.decision_function(fidelity_kernel(S_test[i:i + chunk], S_train)))
    return np.concatenate(out)


def config_name(cfg):
    return (f"{cfg['kind']}-r{cfg['reps']}-{cfg.get('entanglement', 'none')}"
            f"-a{cfg['alpha']}")


def best_qsvm_config(default=None, entangling=False):
    """Best fixed E2 configuration by mean cross-validated PR-AUC on the
    training data. The test set is never used to choose."""
    default = default or {"kind": "ZZ", "reps": 2, "entanglement": "linear", "alpha": 1.0}
    p = RESULTS / "e2_qsvm.csv"
    if not p.exists():
        return default
    df = pd.read_csv(p)
    df = df[~df["config"].str.endswith("aCV")]
    if entangling:                      # only feature maps with two-qubit gates
        df = df[df["kind"] == "ZZ"]
    best = df.groupby("config")["cv_pr_auc"].mean().idxmax()
    r = df[df["config"] == best].iloc[0]
    return {"kind": r["kind"], "reps": int(r["reps"]),
            "entanglement": r["entanglement"], "alpha": float(r["alpha"])}


def best_vqc_config(default=None):
    default = default or {"fm": "ZZ", "fm_reps": 1, "ansatz_reps": 2}
    p = RESULTS / "e3_vqc.csv"
    if not p.exists():
        return default
    df = pd.read_csv(p)
    # chosen by training loss, never by test results
    g = df.groupby(["fm", "fm_reps", "ansatz_reps"])["final_loss"].mean()
    fm, fr, ar = g.idxmin()
    return {"fm": fm, "fm_reps": int(fr), "ansatz_reps": int(ar)}
