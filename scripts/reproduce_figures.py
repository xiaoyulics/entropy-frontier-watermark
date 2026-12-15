#!/usr/bin/env python3
"""Reproduce All Main-Text and Appendix Vector PDF Figures from Verified JSON Logs.

Generates:
  - Main-text figures:
      figures/F1_industrial_overview.pdf
      figures/F2_audit_and_gaps.pdf
      figures/F3_deployed_and_robustness.pdf
  - Appendix multi-scale, solver, and diagnostic figures (8 PDFs) in figures/
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    out_dir = ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd_main = [
        sys.executable,
        str(ROOT / "scripts" / "_render_main_figures.py"),
        "--json-1b",
        str(ROOT / "results" / "industrial_watermark_results.json"),
        "--json-7b",
        str(ROOT / "results" / "flagship_7b_8b_results.json"),
        "--json-32b",
        str(ROOT / "results" / "flagship_30b_32b_results.json"),
        "--out-dir",
        str(out_dir),
    ]
    subprocess.run(cmd_main, cwd=str(ROOT), check=True)

    cmd_app = [
        sys.executable,
        str(ROOT / "scripts" / "_render_appendix_figures.py"),
    ]
    subprocess.run(cmd_app, cwd=str(ROOT), check=True)

    pdfs = sorted(out_dir.glob("*.pdf"))
    print(f"Successfully reproduced {len(pdfs)} vector PDF figures in {out_dir}:")
    for p in pdfs:
        print(f"  - {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
