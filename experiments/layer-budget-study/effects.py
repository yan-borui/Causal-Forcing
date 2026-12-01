import argparse
import json
import os
from pathlib import Path

import numpy as np


parser = argparse.ArgumentParser(
    description="Recompute the original tail differences and the stage B admission rule"
)
parser.add_argument("stage", choices=("A", "B", "C"))
parser.add_argument("--project-layout", action="store_true")
args = parser.parse_args()
stage = args.stage
if args.project_layout:
    baseline = Path(
        "../quota-study/replicate" if stage == "C" else "../segment-diagnostic"
    )
    ref = baseline / "output"
    out = Path("output/seed2" if stage == "C" else "output")
    prompt_file = baseline / "prompts.json"
    if stage == "C":
        winner = Path("winner.txt").read_text().strip()
        if not winner:
            parser.error("No method qualified for stage C")
        methods = [winner]
    else:
        methods = list(json.loads(Path(f"allocations-{stage}.json").read_text()))
else:
    ref = (
        Path(
            "../quota-replication-20261124"
            if stage == "C"
            else "../segment-pilot-20261124"
        )
        / "output"
    )
    out = Path(os.environ["STUDY_OUT"])
    prompt_file = Path("prompts.json")
    methods = json.loads(Path("methods.json").read_text())
prompts = json.loads(prompt_file.read_text(encoding="utf-8"))
effects = {}
for arm in methods:
    row = []
    for metric, key, scale in [
        ("subject", "subject", 100),
        ("quality", "musiq", 1),
        ("motion", "flow_top5_px", 1),
    ]:

        def scores(folder, method):
            return np.array(
                [
                    json.loads(
                        (
                            folder / "scores" / metric / f"{p['id']:03d}-{method}.json"
                        ).read_text()
                    )["segments"][2][key]
                    for p in prompts
                ]
            )

        row.append(float(scale * (scores(out, arm) - scores(ref, "attention")).mean()))
    effects[arm] = row
Path(f"effects-{stage}.json").write_text(json.dumps(effects, indent=2))
if stage == "B":
    eligible = [
        (max(s / 0.5, q / 0.8), arm)
        for arm, (s, q, f) in effects.items()
        if (s >= 0.5 or q >= 0.8) and s >= -0.3 and q >= -0.3 and f >= -3
    ]
    Path("winner.txt").write_text(max(eligible)[1] if eligible else "")
print(stage, effects, flush=True)
