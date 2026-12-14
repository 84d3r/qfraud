"""Circuit builders shared by E5 (simulated noise) and E6 (IBM hardware).

Kernel entries are estimated with the compute-uncompute method: prepare
U(x_i), apply U(x_j)^dagger, measure; K_ij = P(all zeros).
VQC outputs use the same rule as Qiskit's VQC (measured integer mod 2):
P(class 1) is the probability that qubit 0 is measured as 1.
Circuits are transpiled once as parameterised templates for the target
device and then bound to each data point, so every circuit uses the same
qubit layout.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import real_amplitudes
from qiskit.transpiler import generate_preset_pass_manager

from common import feature_map


def kernel_template(cfg, k):
    fm = feature_map(cfg["kind"], k, cfg["reps"], cfg["entanglement"])
    x, y = ParameterVector("x", k), ParameterVector("y", k)
    qc = QuantumCircuit(k)
    qc.compose(fm.assign_parameters(x), inplace=True)
    qc.compose(fm.assign_parameters(y).inverse(), inplace=True)
    qc.measure_all()
    return qc, list(x), list(y)


def vqc_template(cfg, k):
    fm = feature_map(cfg["fm"], k, cfg["fm_reps"], "linear")
    ans = real_amplitudes(k, reps=cfg["ansatz_reps"])
    qc = fm.compose(ans)
    qc.measure_all()
    return qc, list(fm.parameters), list(ans.parameters)


def transpile_template(qc, backend, seed=7):
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                      seed_transpiler=seed)
    return pm.run(qc)


def kernel_circuits(isa, xp, yp, XA, XB, alpha, symmetric):
    """Bound circuits and the (i, j) entry each one estimates."""
    circs, pairs = [], []
    for i, a in enumerate(XA):
        for j, b in enumerate(XB):
            if symmetric and j <= i:
                continue
            bind = dict(zip(xp, alpha * a)) | dict(zip(yp, alpha * b))
            circs.append(isa.assign_parameters(bind))
            pairs.append((i, j))
    return circs, pairs


def vqc_circuits(isa, xp, wp, X, weights):
    wb = dict(zip(wp, weights))
    return [isa.assign_parameters(dict(zip(xp, x)) | wb) for x in X]


def kernel_from_counts(counts_list, pairs, shape, k, symmetric):
    K = np.zeros(shape)
    zero = "0" * k
    for c, (i, j) in zip(counts_list, pairs):
        K[i, j] = c.get(zero, 0) / sum(c.values())
        if symmetric:
            K[j, i] = K[i, j]
    if symmetric:
        np.fill_diagonal(K, 1.0)
    return K


def class1_prob(counts_list):
    """P(qubit 0 = 1); qubit 0 is the rightmost character of a Qiskit bitstring."""
    out = []
    for c in counts_list:
        tot = sum(c.values())
        out.append(sum(v for b, v in c.items() if b.replace(" ", "")[-1] == "1") / tot)
    return np.array(out)


def make_psd(K):
    """Clip negative eigenvalues caused by shot noise / hardware noise."""
    w, V = np.linalg.eigh((K + K.T) / 2)
    return (V * np.clip(w, 0, None)) @ V.T


def alignment(K1, K2):
    return float(np.sum(K1 * K2) / (np.linalg.norm(K1) * np.linalg.norm(K2)))


def ideal_vqc_prob(cfg, k, X, weights):
    """Exact P(class 1) from the statevector (no sampling)."""
    from qiskit.quantum_info import Statevector
    fm = feature_map(cfg["fm"], k, cfg["fm_reps"], "linear")
    ans = real_amplitudes(k, reps=cfg["ansatz_reps"]).assign_parameters(weights)
    odd = np.array([i % 2 for i in range(2 ** k)], bool)   # integer outcome mod 2
    return np.array([np.sum(np.abs(Statevector(fm.assign_parameters(x).compose(ans)).data[odd]) ** 2)
                     for x in X])
