"""E6 - Run the quantum models on a real IBM quantum processor.

Same circuits as E5's "hw" QSVM setup (12 train / 40 test, seed 0) and
E5's VQC set (100 test rows), now on real hardware. Uses the IBM Quantum
account saved on this computer (QiskitRuntimeService.save_account).

  python e6_ibm_hardware.py --dry-run          # count circuits, no submission
  python e6_ibm_hardware.py                    # least busy device
  python e6_ibm_hardware.py --backend ibm_fez  # a specific device
  python e6_ibm_hardware.py --retrieve         # re-download finished jobs

Job IDs are saved to results/e6_jobs.json as soon as the jobs are
submitted, so a lost connection never means re-running (and re-paying
QPU time); use --retrieve instead.
"""
import argparse
import json
import time

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from common import (K_MAIN, RESULTS, Results, balanced_subsample,
                    balanced_test_subset, config_name, feature_map,
                    fidelity_kernel, fit_precomputed_svc, load_json,
                    load_split, log, reduce_features, save_json, statevectors)
import qcircuits as qc
from e5_noise import COLS, SETUPS, SHOTS, VQC_TEST, load_or_train_vqc_weights, two_q, vqc_name


def build(backend):
    setup = load_json("e5_setup.json")
    if setup is None:
        raise SystemExit("Run e5_noise.py first (it fixes the configurations used here).")
    qcfg, vcfg = setup["qsvm"], setup["vqc"]
    _, _, ytr, yte, _ = load_split()
    A, B, _ = reduce_features(K_MAIN, "select")
    s = SETUPS["hw"]
    itr = balanced_subsample(ytr, s["n_train"], 0)
    ite = balanced_test_subset(yte, s["n_test"], 0)
    ktmpl, xp, yp = qc.kernel_template(qcfg, K_MAIN)
    kisa = qc.transpile_template(ktmpl, backend)
    c1, p1 = qc.kernel_circuits(kisa, xp, yp, A[itr], A[itr], qcfg["alpha"], True)
    c2, p2 = qc.kernel_circuits(kisa, xp, yp, B[ite], A[itr], qcfg["alpha"], False)
    w = load_or_train_vqc_weights(vcfg, A, ytr)
    vte = balanced_test_subset(yte, VQC_TEST, 0)
    vt, vxp, vwp = qc.vqc_template(vcfg, K_MAIN)
    visa = qc.transpile_template(vt, backend)
    vc = qc.vqc_circuits(visa, vxp, vwp, B[vte], w)
    return dict(qcfg=qcfg, vcfg=vcfg, A=A, B=B, ytr=ytr, yte=yte, itr=itr, ite=ite,
                vte=vte, w=w, c1=c1, c2=c2, p1=p1, p2=p2, vc=vc, kisa=kisa, visa=visa)


def analyse(d, backend_name, kcounts, vcounts, usage):
    res = Results("e6_hardware", COLS + ["device", "qpu_seconds", "job_id"],
                  ["model", "device", "job_id"])
    qcfg, vcfg = d["qcfg"], d["vcfg"]
    n1 = len(d["c1"])
    Ktr = qc.kernel_from_counts(kcounts[:n1], d["p1"], (len(d["itr"]),) * 2, K_MAIN, True)
    Kte = qc.kernel_from_counts(kcounts[n1:], d["p2"], (len(d["ite"]), len(d["itr"])), K_MAIN, False)
    fm = feature_map(qcfg["kind"], K_MAIN, qcfg["reps"], qcfg["entanglement"])
    Sa = statevectors(fm, d["A"][d["itr"]], qcfg["alpha"])
    Sb = statevectors(fm, d["B"][d["ite"]], qcfg["alpha"])
    Ktr_id, Kte_id = fidelity_kernel(Sa, Sa), fidelity_kernel(Sb, Sa)
    np.savez(RESULTS / f"e6_{backend_name}_kernels.npz", Ktr=Ktr, Kte=Kte)
    ya, yb = d["ytr"][d["itr"]], d["yte"][d["ite"]]
    svc, C = fit_precomputed_svc(qc.make_psd(Ktr), ya, 0)
    sc = svc.decision_function(Kte)
    res.add({"model": "QSVM", "config": config_name(qcfg), "setup": "hw",
             "backend": "hardware", "device": backend_name, "seed": 0,
             "n_train": len(d["itr"]), "n_test": len(d["ite"]),
             "n_circuits": len(kcounts), "shots": SHOTS, "isa_depth": d["kisa"].depth(),
             "two_qubit_gates": two_q(d["kisa"]), "C": C,
             "roc_auc": roc_auc_score(yb, sc), "pr_auc": average_precision_score(yb, sc),
             "accuracy": accuracy_score(yb, (sc >= 0).astype(int)),
             "align_train": qc.alignment(Ktr, Ktr_id), "align_test": qc.alignment(Kte, Kte_id),
             "kernel_mae": float(np.abs(Kte - Kte_id).mean()),
             "qpu_seconds": usage.get("kernel"), "job_id": usage.get("kernel_job")})
    yv = d["yte"][d["vte"]]
    p = qc.class1_prob(vcounts)
    p_id = qc.ideal_vqc_prob(vcfg, K_MAIN, d["B"][d["vte"]], d["w"])
    res.add({"model": "VQC", "config": vqc_name(vcfg), "setup": "vqc100",
             "backend": "hardware", "device": backend_name, "seed": 0, "n_train": 400,
             "n_test": len(yv), "n_circuits": len(vcounts), "shots": SHOTS,
             "isa_depth": d["visa"].depth(), "two_qubit_gates": two_q(d["visa"]),
             "roc_auc": roc_auc_score(yv, p), "pr_auc": average_precision_score(yv, p),
             "accuracy": accuracy_score(yv, (p >= 0.5).astype(int)),
             "prob_mae": float(np.abs(p - p_id).mean()),
             "qpu_seconds": usage.get("vqc"), "job_id": usage.get("vqc_job")})
    log(f"HARDWARE {backend_name}: QSVM ROC-AUC={roc_auc_score(yb, sc):.3f} "
        f"acc={accuracy_score(yb, (sc >= 0).astype(int)):.3f} "
        f"kernel alignment={qc.alignment(Kte, Kte_id):.3f}")
    log(f"HARDWARE {backend_name}: VQC  ROC-AUC={roc_auc_score(yv, p):.3f} "
        f"acc={accuracy_score(yv, (p >= 0.5).astype(int)):.3f} "
        f"|p-p_ideal|={np.abs(p - p_id).mean():.3f}")


def counts_of(result):
    return [r.data.meas.get_counts() for r in result]


def qpu_seconds(job):
    try:
        return float(job.usage())
    except Exception:
        try:
            return float(job.metrics()["usage"]["quantum_seconds"])
        except Exception:
            return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retrieve", action="store_true")
    a = ap.parse_args()
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    service = QiskitRuntimeService()

    if a.retrieve:
        jobs = load_json("e6_jobs.json")
        if not jobs:
            raise SystemExit("No saved jobs in results/e6_jobs.json")
        backend = service.backend(jobs["backend"])
        d = build(backend)
        kj, vj = service.job(jobs["kernel_job"]), service.job(jobs["vqc_job"])
        log("waiting for", kj.job_id(), "and", vj.job_id(), "...")
        analyse(d, jobs["backend"], counts_of(kj.result()), counts_of(vj.result()),
                {"kernel": qpu_seconds(kj), "vqc": qpu_seconds(vj),
                 "kernel_job": kj.job_id(), "vqc_job": vj.job_id()})
        return

    backend = (service.backend(a.backend) if a.backend else
               service.least_busy(operational=True, simulator=False, min_num_qubits=K_MAIN))
    log("device:", backend.name, "| pending jobs:", backend.status().pending_jobs)
    d = build(backend)
    nk, nv = len(d["c1"]) + len(d["c2"]), len(d["vc"])
    log(f"QSVM kernel: {nk} circuits (depth {d['kisa'].depth()}, "
        f"{two_q(d['kisa'])} two-qubit gates); VQC: {nv} circuits; {SHOTS} shots each")
    if a.dry_run:
        log("dry run - nothing submitted")
        return
    sampler = SamplerV2(mode=backend)
    sampler.options.dynamical_decoupling.enable = True
    sampler.options.dynamical_decoupling.sequence_type = "XpXm"
    sampler.options.twirling.enable_gates = True
    sampler.options.twirling.num_randomizations = "auto"
    kj = sampler.run(d["c1"] + d["c2"], shots=SHOTS)
    vj = sampler.run(d["vc"], shots=SHOTS)
    save_json("e6_jobs.json", {"backend": backend.name, "kernel_job": kj.job_id(),
                               "vqc_job": vj.job_id(),
                               "submitted": time.strftime("%Y-%m-%d %H:%M:%S")})
    log("submitted:", kj.job_id(), vj.job_id(), "(saved to results/e6_jobs.json)")
    log("waiting for results (queue time does not use your QPU allowance) ...")
    kres, vres = kj.result(), vj.result()
    analyse(d, backend.name, counts_of(kres), counts_of(vres),
            {"kernel": qpu_seconds(kj), "vqc": qpu_seconds(vj),
             "kernel_job": kj.job_id(), "vqc_job": vj.job_id()})
    log(f"QPU seconds: kernel={qpu_seconds(kj)} vqc={qpu_seconds(vj)}")


if __name__ == "__main__":
    main()
