"""Reproduce the study sequentially with one computational thread."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="rebuild features and all training labels from decoded swaps",
    )
    args = parser.parse_args()
    env = os.environ.copy()
    for prefix in ("OMP", "MKL", "OPENBLAS", "BLIS", "NUMEXPR", "RAYON"):
        env[prefix + "_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    def run(*cmd):
        print("\n>>>", *cmd, flush=True)
        subprocess.run([sys.executable, "-B", *cmd], cwd=ROOT, env=env, check=True)

    if args.full:
        run("prepare.py")
    if args.full or not (ROOT / "data/states.csv.gz").exists():
        run("engine.py")
    run("walk.py")
    run("summarize.py")
    run("regimes.py")
    run("sensitivity.py", *(["--rebuild"] if args.full else []))
    run("-m", "unittest", "-v", "test_study")


if __name__ == "__main__":
    main()
