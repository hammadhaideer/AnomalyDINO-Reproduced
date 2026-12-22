"""Launcher around the authors' unmodified run_anomalydino.py (see shims.py for what is added).
usage (repository root): python reproduction/run_anomalydino.py --rng_seed 0 -- <arguments of run_anomalydino.py>"""
import os, runpy, sys

i = sys.argv.index("--")
rng = int(sys.argv[sys.argv.index("--rng_seed") + 1]) if "--rng_seed" in sys.argv[:i] else 0
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "reproduction")); sys.path.insert(0, ROOT)
import shims
shims.seed_all(rng); shims.patch_hub()
sys.argv = ["run_anomalydino.py"] + sys.argv[i + 1:]
runpy.run_path(os.path.join(ROOT, "run_anomalydino.py"), run_name="__main__")
