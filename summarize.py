"""Print a summary of all results and save it to results/summary.txt.

Main comparison (same 4 features, same balanced 400-row training sets,
same test set, paired by seed): every quantum configuration vs the
classical models. Paired t-test and Wilcoxon signed-rank test on PR-AUC.
"""
import io
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy import stats

from common import RESULTS

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)
M = ["pr_auc", "roc_auc", "recall_at_1pct_fpr", "f1", "mcc"]


def read(name):
    p = RESULTS / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def agg(df, by, cols=M):
    g = df.groupby(by)[cols]
    out = g.mean().round(3).astype(str) + " ± " + g.std().fillna(0).round(3).astype(str)
    out["n"] = g.size()
    return out


def main():
    e1, e2, e3, e4 = read("e1_classical"), read("e2_qsvm"), read("e3_vqc"), read("e4_scaling")
    e5, e6, conc = read("e5_noise"), read("e6_hardware"), read("e4_concentration")
    if e1 is not None:
        print("\n=== E1 classical baselines (mean ± std over seeds) ===")
        print(agg(e1, ["setting", "model"]))
    if e2 is not None:
        print("\n=== E2 QSVM ===")
        print(agg(e2, ["config"], M + ["kernel_offdiag_std"]))
    if e3 is not None:
        print("\n=== E3 VQC ===")
        print(agg(e3, ["config"], M + ["final_loss", "train_accuracy"]))

    # ---- paired comparison on PR-AUC
    rows = []
    if e1 is not None:
        base = e1[e1.setting == "matched-select"].pivot(index="seed", columns="model", values="pr_auc")
        quantum = {}
        if e2 is not None:
            for c, g in e2.groupby("config"):
                quantum[f"QSVM {c}"] = g.set_index("seed")["pr_auc"]
        if e3 is not None:
            for c, g in e3.groupby("config"):
                quantum[f"VQC {c}"] = g.set_index("seed")["pr_auc"]
        for qn, qs in quantum.items():
            for cn in base.columns:
                s = qs.index.intersection(base.index)
                if len(s) < 3:
                    continue
                d = qs.loc[s].values - base.loc[s, cn].values
                t_p = stats.ttest_rel(qs.loc[s], base.loc[s, cn]).pvalue
                try:
                    w_p = stats.wilcoxon(d).pvalue
                except ValueError:
                    w_p = np.nan
                ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d)) \
                    if d.std() > 0 else (d.mean(), d.mean())
                rows.append({"quantum": qn, "classical": cn, "seeds": len(s),
                             "mean_diff_pr_auc": round(d.mean(), 4),
                             "ci95_low": round(ci[0], 4), "ci95_high": round(ci[1], 4),
                             "t_test_p": round(t_p, 4), "wilcoxon_p": round(w_p, 4)})
    if rows:
        print("\n=== Paired comparison: quantum minus classical PR-AUC (negative = classical better) ===")
        print(pd.DataFrame(rows).to_string(index=False))

    if e4 is not None:
        print("\n=== E4 scaling: mean PR-AUC by qubits (k) and training size (n) ===")
        print(e4.pivot_table(index=["model", "k"], columns="n_train", values="pr_auc",
                             aggfunc="mean").round(3))
    if conc is not None:
        print("\n=== E4 kernel concentration (std of off-diagonal kernel values) ===")
        print(conc.pivot_table(index="config", columns="k", values="offdiag_std").round(4))
    if e5 is not None:
        print("\n=== E5 noise (balanced test sets) ===")
        print(e5.groupby(["model", "setup", "backend"])[
            ["roc_auc", "accuracy", "align_test", "kernel_mae", "prob_mae", "two_qubit_gates"]
        ].mean().round(3))
    if e6 is not None:
        print("\n=== E6 IBM hardware ===")
        print(e6[["model", "device", "roc_auc", "accuracy", "align_test", "prob_mae",
                  "two_qubit_gates", "qpu_seconds", "job_id"]].to_string(index=False))


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    text = buf.getvalue()
    sys.stdout.write(text)
    (RESULTS / "summary.txt").write_text(text, encoding="utf-8")
    print(f"\nSaved to {RESULTS / 'summary.txt'}")
