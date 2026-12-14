# Quantum machine learning for FinTech fraud detection: experiments

Research question: *How do quantum kernel (QSVM) and variational (VQC)
classifiers compare with classical models for credit-card fraud detection
under severe class imbalance, a small number of features (qubits) and
realistic hardware noise, and at what cost?*

| Exp | What it measures | Script | Time on a laptop |
|---|---|---|---|
| E0 | Dataset profile, chosen features, machine details | `e0_data.py` | < 1 min |
| E1 | Classical baselines (LogReg, SVM-RBF, Random Forest, XGBoost, MLP) | `e1_classical.py` | 5-10 min |
| E2 | Quantum kernel SVM: feature map, entanglement, depth, bandwidth | `e2_qsvm.py` | 5 min |
| E3 | Variational quantum classifier: encoding, ansatz depth | `e3_vqc.py` | 60-90 min |
| E4 | Scaling with qubits (2-8) and training size (100-600); kernel concentration | `e4_scaling.py` | 10 min |
| E5 | Shot noise and simulated IBM device noise (Fez, Marrakesh, Kingston) | `e5_noise.py` | 5-10 min |
| E6 | Real IBM quantum hardware | `e6_ibm_hardware.py` | queue + about 1-3 min of QPU time |

The same fixed train/test split (70/30, stratified) is used everywhere. The test set is
never resampled, so it keeps the real fraud rate (about 0.17%). Quantum and "matched"
classical models train on the same balanced 400-row samples, use the same 4 features,
and use the same 10 seeds, so the results can be compared pair by pair.

## 1. Set up (PowerShell in VS Code, once)

```powershell
cd "<the folder you unzipped>\qfraud"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If `Activate.ps1` is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## 2. Get the dataset

Download **creditcard.csv** from Kaggle: *Credit Card Fraud Detection* (mlg-ulb/creditcardfraud,
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). You need a free account; the file is
about 144 MB. Put it at `qfraud\data\creditcard.csv`.

## 3. Smoke test (5 minutes)

```powershell
python run_all.py --quick
```
This writes to `results_quick\` (ignore those numbers). It only checks that everything works.

## 4. Full run (about 1.5-2 hours; leave it running)

```powershell
python run_all.py
```
If it stops (sleep, closed laptop, error), run the same command again: finished rows are kept
and skipped. Keep the laptop plugged in and stop it from sleeping.

## 5. IBM hardware (after step 4, because it reuses E5's settings)

Uses the IBM Quantum account already saved on your computer from the PQC study.
```powershell
python e6_ibm_hardware.py --dry-run     # shows circuit counts; submits nothing
python e6_ibm_hardware.py               # least busy device, or add --backend ibm_fez
```
Queue time is free; only processor time counts against the 10 free minutes. Job IDs are saved
to `results\e6_jobs.json` straight away. If the connection drops, **do not re-run**. Use:
```powershell
python e6_ibm_hardware.py --retrieve
```

## 6. Send back

* `results\summary.txt` (or paste what `python summarize.py` prints), and
* the whole `results` folder zipped (CSV files, loss curves and kernel matrices for the figures).
