#!/usr/bin/env python3
"""Regenerate the main-text figures from the released derived data.

The individual plotting scripts live in ``scripts/figures/`` and read only
files under ``data/derived/``.  This wrapper runs them in order and reports the
PDFs that were produced.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "figures/regen_fig1.py",        # Fig. 1: alpha-MSE curves
    "figures/regen_fig2.py",        # Fig. 2: rho_U vs rho_V
    "figures/regen_fig3_main.py",   # Fig. 3: DLinear endpoint/fusion
    "figures/regen_fig3.py",        # SI Fig. S3: DLinear full
    "figures/regen_valtest.py",     # SI Fig. S1: validation vs test
]


def main() -> int:
    failed = []
    for rel in SCRIPTS:
        path = HERE / rel
        print(f"[run] {rel}", flush=True)
        proc = subprocess.run([sys.executable, str(path)], check=False)
        if proc.returncode != 0:
            failed.append(rel)
    if failed:
        print("failed:", ", ".join(failed))
        return 1
    print("all figure scripts finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())