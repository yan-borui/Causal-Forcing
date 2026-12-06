"""Rebuild the paired, prompt-level 20–30 s estimates and the frozen decision."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


METRICS = ("subject", "musiq", "flow_top5_px", "clip_margin_x100", "clip_hits")
SINGLES = ("D1", "D2", "S2", "C1")
SIZE = {"dev": 12, "heldout": 20}
SEED = 20261130


def gate(diff):
    d, q, r, hits = (diff[k] for k in ("subject", "musiq", "flow_top5_px", "clip_hits"))
    main = ((d >= 0.50 and q >= -0.30) or (q >= 0.80 and d >= -0.30)) and r >= -3
    joint = d > 0 and q > 0 and hits > 0
    return main, joint


def select(results):
    """One choice per independent intervention, using only complete development pairs."""
    passed = [a for a in SINGLES if a in results and any(gate(results[a]))]

    def rank(arm):
        row = results[arm]
        return (
            row["subject"] / 0.50 + row["musiq"] / 0.80,
            row["clip_hits"],
            row["flow_top5_px"],
        )

    winners = []
    for group in (("D1", "D2"), ("S2",), ("C1",)):
        pool = [a for a in group if a in passed]
        if pool:
            winners.append(max(pool, key=rank))
    best = max(winners, key=rank) if winners else None
    if len(winners) >= 2:
        combo = "+".join(winners)
        plan = [("dev", combo), ("heldout", best), ("heldout", combo)]
    elif best:
        plan = [("heldout", best), ("dev", "C1_125" if best == "C1" else "D2+S2")]
    else:
        plan = [("dev", "D2+C1_120"), ("dev", "S2_085")]
    return dict(passed=passed, dimensions=winners, best=best, plan=plan)


def write_csv(file, rows):
    if not rows:
        return
    tmp = file.with_suffix(".partial")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def compute(pairs):
    summary, dev = [], {}
    for split, n in SIZE.items():
        draws = np.random.default_rng(SEED).integers(0, n, (20000, n))
        groups = {}
        for row in pairs:
            if row["split"] == split:
                groups.setdefault(row["arm"], {}).setdefault(row["metric"], []).append(
                    row
                )
        for arm, metrics in groups.items():
            assert set(metrics) == set(METRICS)
            deltas = {}
            identities = None
            for field in METRICS:
                group = metrics[field]
                ids = [(int(r["id"]), int(r["seed"])) for r in group]
                assert len(group) == len(set(ids)) == n and (
                    identities is None or identities == ids
                )
                identities = ids
                ref = np.array([float(r["attention"]) for r in group])
                cur = np.array([float(r["value"]) for r in group])
                diff = cur - ref
                assert np.isfinite(diff).all() and np.array_equal(
                    diff, [float(r["delta"]) for r in group]
                )
                low, high = np.quantile(diff[draws].mean(1), [0.025, 0.975])
                deltas[field] = float(diff.mean())
                summary.append(
                    dict(
                        split=split,
                        arm=arm,
                        start=20,
                        metric=field,
                        n=n,
                        attention=ref.mean(),
                        value=cur.mean(),
                        delta=diff.mean(),
                        ci_low=low,
                        ci_high=high,
                        positive=int((diff > 0).sum()),
                        negative=int((diff < 0).sum()),
                        ties=int((diff == 0).sum()),
                    )
                )
            if split == "dev":
                dev[arm] = deltas
    return summary, dev


def collect(base, jobs):
    pairs, checks, historical = [], [], []
    for split, arm in jobs:
        manifest = "prompts.json" if split == "dev" else "prompts_heldout.json"
        prompts = read(base / "reference" / manifest)
        assert len(prompts) == SIZE[split]
        for prompt in prompts:
            pid, seed = prompt["id"], prompt["seed"]
            key = f"{pid:03d}-{arm}"
            ref = read(base / "metrics" / f"{pid:03d}-attention.json")
            cur = read(base / "metrics" / (key + ".json"))
            audit = read(base / "output/checks" / (key + ".json"))
            for row, method in ((ref, "attention"), (cur, arm), (audit, arm)):
                assert (row["id"], row["seed"], row["split"], row["arm"]) == (
                    pid,
                    seed,
                    split,
                    method,
                )
            assert audit["prefix_equal"] and audit["noise_sample_equal"]
            rolls, gates = audit["rolls"], audit["gates"]
            gaps = [r[-1] for r in rolls]
            checks.append(
                dict(
                    split=split,
                    arm=arm,
                    id=pid,
                    seed=seed,
                    prefix_equal=True,
                    noise_sample_equal=True,
                    pc_events=audit["pc_events"],
                    rolls=len(rolls),
                    first_rotation=rolls[0][2] if rolls else "",
                    gap_min=min(gaps, default=""),
                    gap_max=max(gaps, default=""),
                    candidates=len(gates),
                    accepted=sum(g[-1] for g in gates),
                    min_cos=min((g[2] for g in gates), default=""),
                    max_cos=max((g[2] for g in gates), default=""),
                    scaled=audit["scaled"],
                    seconds=audit["elapsed"],
                    dit_mib=audit["dit_mib"],
                    vae_mib=audit["vae_mib"],
                )
            )
            for metric in METRICS:
                a, b = ref["scores"][metric], cur["scores"][metric]
                pairs.append(
                    dict(
                        split=split,
                        arm=arm,
                        id=pid,
                        seed=seed,
                        start=20,
                        metric=metric,
                        attention=a,
                        value=b,
                        delta=b - a,
                    )
                )
                original = ref["history"][metric]
                if not any(
                    r["id"] == pid and r["metric"] == metric for r in historical
                ):
                    historical.append(
                        dict(
                            split=split,
                            id=pid,
                            seed=seed,
                            metric=metric,
                            archived=original,
                            rescored=a,
                            delta=a - original,
                        )
                    )
    return pairs, checks, historical


def export(folder, jobs=None):
    if jobs is None:
        with (folder / "paired.csv").open(encoding="utf-8", newline="") as f:
            pairs = list(csv.DictReader(f))
    else:
        pairs, checks, historical = collect(folder, jobs)
        write_csv(folder / "paired.csv", pairs)
        write_csv(folder / "mechanism.csv", checks)
        write_csv(folder / "reference.csv", historical)
    summary, dev = compute(pairs)
    write_csv(folder / "summary.csv", summary)
    write_csv(
        folder / "gates.csv",
        [
            dict(
                arm=arm,
                **diff,
                main=gate(diff)[0],
                joint=gate(diff)[1],
                passed=any(gate(diff)),
            )
            for arm, diff in dev.items()
            if arm in SINGLES
        ],
    )
    return select(dev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    decision = export(args.folder)
    print(json.dumps(decision, indent=2))
