"""Pair prompts before pooling seeds, using the server or the collected project layout."""

import argparse
from pathlib import Path
import csv
import json

import numpy as np


def read(file):
    return json.loads(file.read_text())


def write_csv(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--project-layout",
    action="store_true",
    help="Use the collected course project directories",
)
parser.add_argument(
    "--scores-only",
    action="store_true",
    help="Recompute tables using scores, without opening videos",
)
args = parser.parse_args()
out = Path("output")
runs = Path("..")
pilot = runs / (
    "segment-diagnostic" if args.project_layout else "segment-pilot-20261124"
)
rep = runs / (
    "quota-study/replicate" if args.project_layout else "quota-replication-20261124"
)
capped = runs / (
    "quota-study/paired" if args.project_layout else "quota-study-20261124"
)
sliding = runs / ("sliding-baseline" if args.project_layout else "causal-sliding-21")
official = runs / ("official-long" if args.project_layout else "causal-official-30")
prompts = read(pilot / "prompts.json")
winner = Path("winner.txt").read_text().strip()
arms = list(read(Path("allocations-A.json"))) + list(read(Path("allocations-B.json")))
controls = ["attention", "mixture", "capped", "causal_official_long", "causal_sliding"]
metrics = [
    ("subject", "subject", 100),
    ("quality", "musiq", 1),
    ("motion", "flow_top5_px", 1),
]


def location(arm, pid, second):
    if arm in ("causal_sliding", "causal_official_long"):
        folder = sliding if arm == "causal_sliding" else official
        return folder / "output", str((34000 if second else 24000) + pid)
    if arm in controls:
        folder = rep if second else capped if arm == "capped" else pilot
        return folder / "output", f"{pid:03d}-{arm}"
    return out / "seed2" if second else out, f"{pid:03d}-{arm}"


def matrix(arm, second):
    rows = []
    for p in prompts:
        folder, stem = location(arm, p["id"], second)
        cols = []
        for metric, key, scale in metrics:
            record = read(folder / "scores" / metric / (stem + ".json"))
            assert record["id"] == p["id"] and record["method"] == arm
            cols.append([s[key] * scale for s in record["segments"]])
        rows.append(np.array(cols).T)
    return np.array(rows)


rng = np.random.default_rng(20261126)
indices = rng.integers(0, len(prompts), size=(20000, len(prompts)))
summary, paired, raw = [], [], []
for comparison, methods, seeds in [("seed1", controls + arms, [False])] + (
    [("both", controls + [winner], [False, True])] if winner else []
):
    matrices = {arm: np.stack([matrix(arm, s) for s in seeds]) for arm in methods}
    for arm, scores in matrices.items():
        means = scores.mean(axis=(0, 1))
        for i in range(3):
            summary.append(
                dict(
                    sample=comparison,
                    method=arm,
                    start=10 * i,
                    subject_pp=means[i, 0],
                    musiq=means[i, 1],
                    flow=means[i, 2],
                )
            )
        for ref in ("attention", "causal_sliding"):
            delta = scores - matrices[ref]
            clusters = delta.mean(axis=0)
            cis = np.quantile(clusters[indices].mean(axis=1), [0.025, 0.975], axis=0)
            for seg in range(3):
                for k, (_, metric, _) in enumerate(metrics):
                    paired.append(
                        dict(
                            sample=comparison,
                            method=arm,
                            reference=ref,
                            start=10 * seg,
                            metric=metric,
                            delta=clusters[:, seg, k].mean(),
                            ci_low=cis[0, seg, k],
                            ci_high=cis[1, seg, k],
                        )
                    )
            if ref == "attention":
                for si, second in enumerate(seeds):
                    for j, p in enumerate(prompts):
                        raw.append(
                            dict(
                                sample=comparison,
                                method=arm,
                                id=p["id"],
                                seed=(34000 if second else 24000) + p["id"],
                                subject_pp=delta[si, j, 2, 0],
                                musiq=delta[si, j, 2, 1],
                                flow=delta[si, j, 2, 2],
                            )
                        )
write_csv(out / "paired-differences.csv", paired)
write_csv(out / "per-prompt-tail.csv", raw)
(out / "summary.json").write_text(
    json.dumps(
        dict(
            means=summary,
            winner=winner or None,
            bootstrap_clusters=len(prompts),
            bootstrap_draws=20000,
        ),
        indent=2,
    )
)
if args.scores_only:
    raise SystemExit(0)

import av
from PIL import Image, ImageDraw

brightness = []
for pid in (1, 17):
    methods = ["attention", "causal_sliding"] + arms
    times = (328, 363, 392, 456)
    page = Image.new("RGB", (145 + 220 * len(times), 32 + 135 * len(methods)), "white")
    draw = ImageDraw.Draw(page)
    for j, t in enumerate(times):
        draw.text((150 + 220 * j, 8), f"{t / 16:.2f} s", fill="black")
    for row, arm in enumerate(methods):
        folder, stem = location(arm, pid, False)
        draw.text((3, 80 + 135 * row), arm, fill="black")
        light = []
        with av.open(str(folder / "videos" / (stem + ".mp4"))) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i >= 480:
                    break
                if i < 320 or (i % 4 and i not in times):
                    continue
                img = frame.to_image()
                if i in times:
                    page.paste(
                        img.resize((220, 127)),
                        (145 + 220 * times.index(i), 32 + 135 * row),
                    )
                if pid == 1 and i % 4 == 0:
                    lum = np.asarray(
                        img.convert("L").resize((208, 120), Image.Resampling.BOX)
                    )
                    light.append([lum.mean(), 100 * (lum < 32).mean()])
        if light:
            luma, dark = np.mean(light, axis=0)
            brightness.append(
                dict(id=pid, seed=24001, method=arm, start=20, luma=luma, dark_pct=dark)
            )
    page.save(out / f"frames-{pid:03d}.jpg", quality=94)
write_csv(out / "workshop-brightness.csv", brightness)
