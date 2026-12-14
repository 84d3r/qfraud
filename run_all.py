"""Run E0-E5 in order, then print the summary.

  python run_all.py           # full run (about 2-3 hours on a laptop)
  python run_all.py --quick   # 5-minute smoke test into results_quick/

Interrupted? Run the same command again: finished rows are skipped.
E6 (IBM hardware) is run separately: python e6_ibm_hardware.py
"""
import os
import subprocess
import sys
import time

STEPS = ["e0_data.py", "e1_classical.py", "e2_qsvm.py", "e3_vqc.py",
         "e4_scaling.py", "e5_noise.py", "summarize.py"]

if __name__ == "__main__":
    env = dict(os.environ)
    if "--quick" in sys.argv:
        env["QF_QUICK"] = "1"
    here = os.path.dirname(os.path.abspath(__file__))
    for s in STEPS:
        t = time.time()
        print(f"\n######## {s} ########", flush=True)
        r = subprocess.run([sys.executable, os.path.join(here, s)], env=env, cwd=here)
        if r.returncode != 0:
            sys.exit(f"{s} failed (exit {r.returncode}). Fix it and run again; "
                     "completed work is kept.")
        print(f"######## {s} done in {(time.time() - t) / 60:.1f} min", flush=True)
