"""Build prompt-level differences and percentile intervals. Default to the delivered CSV."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = ("D2_C1_108", "D2_C1_112", "D2_C1_step0_115")
REFERENCES = ("attention", "D2", "D2+C1_120")
METRICS = ("subject", "musiq", "flow_top5_px", "clip_margin_x100", "clip_hits")
TRACKS = (
    "grid_px",
    "local_p90_px",
    "track_p90_px",
    "rgb_span",
    "extreme_pct",
    "exact",
    "median_mad",
)


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def table(file):
    with file.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(file, rows):
    tmp = file.with_suffix(".part")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)


def score(folder, p, arm, ids):
    key = f"{p['id']:03d}-{arm}.json"
    row = read(folder / "metrics" / key)
    assert (row["split"], row["arm"], row["id"], row["seed"]) == (
        "dev",
        arm,
        p["id"],
        p["seed"],
    )
    raw = row["raw"]
    assert [len(raw[k]) for k in ("subject", "quality", "motion")] == [159, 160, 79]
    assert raw["clip"]["text_ids"] == ids and raw["clip"]["frames"] == [
        0,
        320,
        352,
        384,
        416,
        448,
        479,
    ]
    assert set(row["scores"]) == set(METRICS)
    if arm in ARMS:
        check = read(folder / "output/checks" / key)
        assert (check["arm"], check["seed"], check["id"]) == (arm, p["seed"], p["id"])
        assert (
            check["prefix_equal"]
            and check["noise_sample_equal"]
            and check["pc_events"] == check["gap"] == 0
        )
        assert check["rolls"] == 1020 and check["scaled"] == [
            1020,
            0 if arm == ARMS[2] else 1020,
            0,
            0,
            0,
        ]
    return row["scores"]


def collect(base, smoke):
    old = base.parent / "20261207/cache-stage"
    prompts = read(old / "reference/prompts.json")
    ids = [p["id"] for p in prompts]
    assert len(ids) == len(set(ids)) == 12
    motion = {
        (int(r["id"]), r["arm"]): r for r in table(base / "diagnostic/motion.csv")
    }
    rows = []
    for p in prompts[:1] if smoke else prompts:
        pid, seed = p["id"], p["seed"]
        assert seed == 24000 + pid
        ref = [score(old, p, arm, ids) for arm in REFERENCES]
        for arm in ARMS[:1] if smoke else ARMS:
            result = score(base, p, arm, ids)
            for key in METRICS:
                rows.append(
                    dict(
                        arm=arm,
                        id=pid,
                        seed=seed,
                        start=20,
                        metric=key,
                        attention=ref[0][key],
                        D2=ref[1][key],
                        combo120=ref[2][key],
                        value=result[key],
                        delta=result[key] - ref[0][key],
                        matched="",
                    )
                )
        a, b = [motion[pid, arm] for arm in ("attention", "D2+C1_120")]
        assert int(a["seed"]) == int(b["seed"]) == seed and a["matched"] == b["matched"]
        for key in TRACKS:
            rows.append(
                dict(
                    arm="D2+C1_120",
                    id=pid,
                    seed=seed,
                    start=20,
                    metric=key,
                    attention=a[key],
                    D2="",
                    combo120="",
                    value=b[key],
                    delta=float(b[key]) - float(a[key]),
                    matched=a["matched"] if key in TRACKS[:3] else "",
                )
            )
    return rows


def summarize(rows, smoke):
    n = 1 if smoke else 12
    ids = sorted({(int(r["id"]), int(r["seed"])) for r in rows})
    assert len(ids) == n and all(seed == 24000 + pid for pid, seed in ids)
    draws = np.random.default_rng(20261130).integers(0, n, (20000, n))
    summary = []
    for arm in (*((ARMS[:1]) if smoke else ARMS), "D2+C1_120"):
        diagnostic = arm == "D2+C1_120"
        for name, col in zip(REFERENCES, ("attention", "D2", "combo120")):
            if diagnostic and name != "attention":
                continue
            for field in TRACKS if diagnostic else METRICS:
                group = sorted(
                    (r for r in rows if r["arm"] == arm and r["metric"] == field),
                    key=lambda r: int(r["id"]),
                )
                assert [(int(r["id"]), int(r["seed"])) for r in group] == ids
                base = np.array([float(r[col]) for r in group])
                values = np.array([float(r["value"]) for r in group])
                diff = values - base
                assert np.isfinite(diff).all()
                if name == "attention":
                    assert np.array_equal(diff, [float(r["delta"]) for r in group])
                low, high = np.quantile(diff[draws].mean(1), [0.025, 0.975])
                summary.append(
                    dict(
                        arm=arm,
                        reference=name,
                        start=20,
                        metric=field,
                        n=n,
                        baseline=base.mean(),
                        value=values.mean(),
                        delta=diff.mean(),
                        ci_low=low,
                        ci_high=high,
                        positive=int((diff > 0).sum()),
                        negative=int((diff < 0).sum()),
                        ties=int((diff == 0).sum()),
                        matched=sum(int(r["matched"]) for r in group)
                        if group[0]["matched"]
                        else "",
                    )
                )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        type=Path,
        help="Rebuild the input table from the dated server directory",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="One development prompt, first arm only"
    )
    args = parser.parse_args()
    folder = args.run or Path(__file__).resolve().parent
    rows = collect(folder, args.smoke) if args.run else table(folder / "paired.csv")
    summary = summarize(rows, args.smoke)
    if args.smoke:
        print(
            "Checked first paired prompt",
            len(rows),
            "measurements",
            len(summary),
            "contrasts",
        )
    else:
        if args.run:
            write(folder / "paired.csv", rows)
        write(folder / "summary.csv", summary)
        for r in summary:
            if r["reference"] == "attention":
                print(
                    r["arm"],
                    r["metric"],
                    *(round(r[k], 4) for k in ("delta", "ci_low", "ci_high")),
                )
