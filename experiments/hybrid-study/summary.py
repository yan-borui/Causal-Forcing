import argparse
import csv
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("seed", type=int, choices=(1, 2))
parser.add_argument(
    "--project-layout",
    action="store_true",
    help="Use the collected course project directories",
)
args = parser.parse_args()
seed = args.seed
base = (
    Path(__file__).resolve().parent if args.project_layout else Path("../hybrid-study")
)
method_file = (
    base / ("methods.json" if seed == 1 else "winners.json")
    if args.project_layout
    else Path("methods.json")
)
arms = json.loads(method_file.read_text())
if not arms:
    parser.error("No configuration advanced to this seed")
prompt_file = (
    base.parent / "segment-diagnostic/prompts.json"
    if args.project_layout
    else Path("prompts.json")
)
prompts = json.loads(prompt_file.read_text(encoding="utf-8"))
draws = np.random.default_rng(20261127).integers(0, len(prompts), (20000, len(prompts)))
rows = []
eligible = []
for arm in arms:
    effects = {}
    for ref in ["attention", "causal_sliding"]:
        samples = []
        for s in range(1, seed + 1):
            if args.project_layout:
                folder = (
                    base / "output" if s == 1 else base / "output/seed2"
                ) / "scores"
                baseline = (
                    base.parent
                    / (
                        "sliding-baseline"
                        if ref == "causal_sliding"
                        else "segment-diagnostic"
                        if s == 1
                        else "quota-study/replicate"
                    )
                    / "output/scores"
                )
            else:
                folder = Path(f"../hybrid-study-seed{s}/output/scores")
                baseline = (
                    Path(
                        "../"
                        + (
                            "causal-sliding-21"
                            if ref == "causal_sliding"
                            else "segment-pilot-20261124"
                            if s == 1
                            else "quota-replication-20261124"
                        )
                    )
                    / "output/scores"
                )
            pairs = []
            for p in prompts:
                pid = p["id"]
                stem = (
                    f"{pid:03d}-{ref}"
                    if ref == "attention"
                    else str((24000 if s == 1 else 34000) + pid)
                )
                delta = []
                for metric, key, scale in [
                    ("subject", "subject", 100),
                    ("quality", "musiq", 1),
                    ("motion", "flow_top5_px", 1),
                ]:

                    def score(file):
                        return json.loads(file.read_text())["segments"][2][key] * scale

                    delta.append(
                        score(folder / metric / f"{pid:03d}-{arm}.json")
                        - score(baseline / metric / (stem + ".json"))
                    )
                pairs.append(delta)
            samples.append(pairs)
        clusters = np.mean(samples, axis=0)
        means = clusters.mean(axis=0)
        low, high = np.quantile(clusters[draws].mean(axis=1), [0.025, 0.975], axis=0)
        effects[ref] = means, low
        for k, key in enumerate(["subject_pp", "MUSIQ", "flow_px"]):
            rows.append([arm, ref, key, means[k], low[k], high[k], len(prompts) * seed])
    (a, b, c), _ = effects["attention"]
    _, sl = effects["causal_sliding"]
    if (
        (a >= 0.5 or b >= 0.8)
        and a >= -0.3
        and b >= -0.3
        and c >= -3
        and max(sl[:2]) > 0
    ):
        eligible.append((a / 0.5 + b / 0.8, arm))
with (base / f"paired-seed{seed}.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        ["method", "reference", "metric", "mean_difference", "ci_low", "ci_high", "n"]
    )
    w.writerows(rows)
if seed == 1:
    (base / "winners.json").write_text(
        json.dumps([arm for _, arm in sorted(eligible, reverse=True)[:3]])
    )
