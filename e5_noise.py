"""E5 - Effect of shot noise and realistic device noise (simulated).

The best QSVM (from E2) and best VQC (from E3) are run as real circuits on:
  ideal           exact statevector (reference)
  shots           noiseless simulator, 1024 shots (sampling error only)
  FakeFez / FakeMarrakesh / FakeKingston
                  noise models of the IBM Heron processors used for the
                  Shor/BB84 runs in the PQC study (calibration snapshots)
QSVM setups (balanced train / balanced test, from the real data):
  small : 30 train / 60 test, seeds 0-2
  hw    : 12 train / 40 test, seed 0  (identical to the E6 hardware run)
VQC: weights trained in E3 (seed 0), evaluated on 100 balanced test rows.
Because the noise/hardware test sets are balanced (50% fraud), compare
ROC-AUC and accuracy across backends, not with the PR-AUC of E1-E4.
"""
import time

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from common import (K_MAIN, QUICK, RESULTS, Results, balanced_subsample,
                    balanced_test_subset, best_qsvm_config, best_vqc_config,
                    config_name, feature_map, fidelity_kernel,
                    fit_precomputed_svc, load_json, load_split, log,
                    reduce_features, save_json, statevectors)
import qcircuits as qc

SHOTS = 1024
BACKENDS = ["ideal", "shots", "FakeFez", "FakeMarrakesh", "FakeKingston"]
SETUPS = {"small": {"n_train": 30, "n_test": 60, "seeds": [0] if QUICK else [0, 1, 2]},
          "hw": {"n_train": 12, "n_test": 40, "seeds": [0]}}
VQC_TEST = 100
COLS = ["model", "config", "setup", "backend", "seed", "n_train", "n_test",
        "n_circuits", "shots", "isa_depth", "two_qubit_gates", "C", "roc_auc",
        "pr_auc", "accuracy", "align_train", "align_test", "kernel_mae",
        "prob_mae", "run_s"]


def get_sim(name):
    from qiskit_aer import AerSimulator
    if name == "shots":
        return AerSimulator()
    import qiskit_ibm_runtime.fake_provider as fp
    return AerSimulator.from_backend(getattr(fp, name)())


def run_counts(sim, circs, seed, chunk=2000):
    out = []
    for i in range(0, len(circs), chunk):
        r = sim.run(circs[i:i + chunk], shots=SHOTS, seed_simulator=seed).result()
        out += [r.get_counts(j) for j in range(len(circs[i:i + chunk]))]
    return out


def two_q(isa):
    ops = isa.count_ops()
    return int(sum(ops.get(g, 0) for g in ("cz", "ecr", "cx", "rzz")))


def vqc_name(c):
    return f"{c['fm']}-r{c['fm_reps']}_RA-r{c['ansatz_reps']}"


def load_or_train_vqc_weights(cfg, A, ytr):
    p = RESULTS / f"e3_weights_{vqc_name(cfg)}_seed0.npy"
    if p.exists():
        return np.load(p)
    log("E3 weights not found - training VQC here (seed 0) ...")
    from e3_vqc import build_vqc
    from common import N_TRAIN
    idx = balanced_subsample(ytr, N_TRAIN, 0)
    vqc, _, _ = build_vqc(cfg, 0, [])
    vqc.fit(A[idx], ytr[idx])
    np.save(p, np.asarray(vqc.weights))
    return np.asarray(vqc.weights)


def main():
    qcfg, vcfg = best_qsvm_config(entangling=True), best_vqc_config()
    save_json("e5_setup.json", {"qsvm": qcfg, "vqc": vcfg, "shots": SHOTS,
                                "setups": SETUPS, "vqc_test": VQC_TEST})
    log("QSVM config:", config_name(qcfg), "| VQC config:", vqc_name(vcfg))
    res = Results("e5_noise", COLS, ["model", "setup", "backend", "seed"])
    _, _, ytr, yte, _ = load_split()
    A, B, _ = reduce_features(K_MAIN, "select")
    fm = feature_map(qcfg["kind"], K_MAIN, qcfg["reps"], qcfg["entanglement"])
    ktmpl, xp, yp = qc.kernel_template(qcfg, K_MAIN)
    sims = {}

    # ------------------------------------------------------------ QSVM
    for setup, s in SETUPS.items():
        for seed in s["seeds"]:
            itr = balanced_subsample(ytr, s["n_train"], seed)
            ite = balanced_test_subset(yte, s["n_test"], seed)
            Xa, ya, Xb, yb = A[itr], ytr[itr], B[ite], yte[ite]
            Sa, Sb = statevectors(fm, Xa, qcfg["alpha"]), statevectors(fm, Xb, qcfg["alpha"])
            Ktr_id, Kte_id = fidelity_kernel(Sa, Sa), fidelity_kernel(Sb, Sa)
            if setup == "hw":
                np.savez(RESULTS / "e5_hw_ideal_kernels.npz", Ktr=Ktr_id, Kte=Kte_id,
                         itr=itr, ite=ite)
            for be in BACKENDS:
                if res.has(model="QSVM", setup=setup, backend=be, seed=seed):
                    continue
                t = time.time()
                row = {"model": "QSVM", "config": config_name(qcfg), "setup": setup,
                       "backend": be, "seed": seed, "n_train": len(itr), "n_test": len(ite)}
                if be == "ideal":
                    Ktr, Kte = Ktr_id, Kte_id
                    row.update(n_circuits=0, shots=0)
                else:
                    sim = sims.setdefault(be, get_sim(be))
                    isa = qc.transpile_template(ktmpl, sim)
                    c1, p1 = qc.kernel_circuits(isa, xp, yp, Xa, Xa, qcfg["alpha"], True)
                    c2, p2 = qc.kernel_circuits(isa, xp, yp, Xb, Xa, qcfg["alpha"], False)
                    cnt = run_counts(sim, c1 + c2, seed)
                    Ktr = qc.kernel_from_counts(cnt[:len(c1)], p1, Ktr_id.shape, K_MAIN, True)
                    Kte = qc.kernel_from_counts(cnt[len(c1):], p2, Kte_id.shape, K_MAIN, False)
                    row.update(n_circuits=len(c1) + len(c2), shots=SHOTS,
                               isa_depth=isa.depth(), two_qubit_gates=two_q(isa))
                    if setup == "hw":
                        np.savez(RESULTS / f"e5_hw_{be}_kernels.npz", Ktr=Ktr, Kte=Kte)
                svc, C = fit_precomputed_svc(qc.make_psd(Ktr), ya, seed)
                sc = svc.decision_function(Kte)
                row.update(C=C, roc_auc=roc_auc_score(yb, sc),
                           pr_auc=average_precision_score(yb, sc),
                           accuracy=accuracy_score(yb, (sc >= 0).astype(int)),
                           align_train=qc.alignment(Ktr, Ktr_id),
                           align_test=qc.alignment(Kte, Kte_id),
                           kernel_mae=float(np.abs(Kte - Kte_id).mean()),
                           run_s=time.time() - t)
                res.add(row)
                log(f"QSVM {setup:5s} seed={seed} {be:14s} ROC-AUC={row['roc_auc']:.3f} "
                    f"acc={row['accuracy']:.3f} align={row['align_test']:.3f}")

    # ------------------------------------------------------------- VQC
    w = load_or_train_vqc_weights(vcfg, A, ytr)
    ite = balanced_test_subset(yte, VQC_TEST, 0)
    Xb, yb = B[ite], yte[ite]
    p_id = qc.ideal_vqc_prob(vcfg, K_MAIN, Xb, w)
    vt, vxp, vwp = qc.vqc_template(vcfg, K_MAIN)
    for be in BACKENDS:
        if res.has(model="VQC", setup="vqc100", backend=be, seed=0):
            continue
        t = time.time()
        row = {"model": "VQC", "config": vqc_name(vcfg), "setup": "vqc100",
               "backend": be, "seed": 0, "n_train": 400, "n_test": len(ite)}
        if be == "ideal":
            p = p_id
            row.update(n_circuits=0, shots=0)
        else:
            sim = sims.setdefault(be, get_sim(be))
            isa = qc.transpile_template(vt, sim)
            p = qc.class1_prob(run_counts(sim, qc.vqc_circuits(isa, vxp, vwp, Xb, w), 0))
            row.update(n_circuits=len(Xb), shots=SHOTS, isa_depth=isa.depth(),
                       two_qubit_gates=two_q(isa))
        row.update(roc_auc=roc_auc_score(yb, p), pr_auc=average_precision_score(yb, p),
                   accuracy=accuracy_score(yb, (p >= 0.5).astype(int)),
                   prob_mae=float(np.abs(p - p_id).mean()), run_s=time.time() - t)
        res.add(row)
        log(f"VQC  {be:14s} ROC-AUC={row['roc_auc']:.3f} acc={row['accuracy']:.3f} "
            f"|p-p_ideal|={row['prob_mae']:.3f}")


if __name__ == "__main__":
    main()
