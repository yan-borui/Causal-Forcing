"""Recompute the report's secondary analyses on CPU from the archived measurements."""

import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    for script, args in (
        ("quota_effects.py", []),
        ("diversity_tradeoff.py", []),
        ("coverage_prediction.py", []),
        ("layer_effects.py", []),
        ("layer_robustness.py", []),
        ("future_reads.py", []),
        ("prefix_drift.py", []),
        ("prompt_sensitivity.py", []),
        ("image_motion.py", ["--summarize"]),
        ("action-review/summarize.py", []),
        ("action-review/peacock_summary.py", []),
    ):
        print(" ".join([script, *args]), flush=True)
        subprocess.run([sys.executable, str(directory / script), *args], check=True)
