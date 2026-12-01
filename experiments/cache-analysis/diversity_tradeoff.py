"""Recover the mean frame-diversity score of the three same-cache selections."""

import argparse
import csv
import gzip
import json
from collections import defaultdict

import numpy as np

from quota_effects import BUDGET, OUT, PROJECT


def score_event(event, weight):
    frames = np.asarray(event["frames"], dtype=int)
    frame_ids, available, capped, native = frames.T
    diversity = np.asarray(event["diversity_z"], dtype=float)
    raw_counts = dict(event["additive_frames"])
    raw = np.array([raw_counts.get(frame, 0) for frame in frame_ids])
    if (
        len(diversity) != len(frames)
        or not np.all(np.isfinite(diversity))
        or not np.all(np.diff(frame_ids) > 0)
        or set(raw_counts).difference(frame_ids)
        or any(
            count.sum() != BUDGET or (count > available).any()
            for count in (native, raw, capped)
        )
        or native.max() != event["native_cap"]
        or capped.max() > native.max()
    ):
        raise ValueError("Unmatched diversity scores and selection histograms")
    d_native, d_raw, d_capped = [
        counts @ diversity / BUDGET for counts in (native, raw, capped)
    ]
    gain = d_capped - d_native
    return dict(
        d_native=d_native,
        d_raw=d_raw,
        d_capped=d_capped,
        raw_minus_native=d_raw - d_native,
        capped_minus_native=gain,
        raw_minus_capped=d_raw - d_capped,
        attention_loss_upper=weight / (1 - weight) * gain,
        changed_token_pct=100 * (1 - event["overlap"] / BUDGET),
    )


def read_run(cohort, folder, prompts, method, weight):
    expected = {(layer, q) for layer in (0, 14, 29) for q in range(21, 123, 6)}
    rows = []
    for prompt in prompts:
        pid = prompt["id"]
        stem = f"{pid:03d}-{method}"
        meta = json.loads(
            (folder / "meta" / (stem + ".json")).read_text(encoding="utf-8")
        )
        if (meta["id"], meta["method"], meta["seed"], meta["events"]) != (
            pid,
            method,
            prompt["seed"],
            510,
        ):
            raise ValueError(f"Mismatched run metadata for {stem}")
        seen = set()
        with gzip.open(folder / "traces" / (stem + ".jsonl.gz"), "rt") as stream:
            for line in stream:
                event = json.loads(line)
                key = event["layer"], event["query"]
                if key in seen:
                    raise ValueError(f"Repeated event for {stem} {key}")
                seen.add(key)
                start = 10 * (max(0, 4 * event["query"] - 3) // 160)
                rows.append(
                    dict(
                        cohort=cohort,
                        id=pid,
                        seed=meta["seed"],
                        layer=key[0],
                        query=key[1],
                        start=start,
                        weight=weight,
                        **score_event(event, weight),
                    )
                )
        if seen != expected:
            raise ValueError(f"Incomplete event set for {stem}")
    return rows


def save_tables(output, rows):
    by_cohort = defaultdict(list)
    for row in rows:
        by_cohort[row["cohort"], row["start"]].append(row)
        if row["cohort"] == "development_50" and row["seed"] == 24000 + row["id"]:
            by_cohort["first_seed_50", row["start"]].append(row)
    keys = (
        "d_native",
        "d_raw",
        "d_capped",
        "raw_minus_native",
        "capped_minus_native",
        "raw_minus_capped",
        "attention_loss_upper",
        "changed_token_pct",
    )
    summary = []
    for (cohort, start), events in by_cohort.items():
        ids = sorted({r["id"] for r in events})
        draws = np.random.default_rng(20261130).integers(0, len(ids), (20000, len(ids)))
        for metric in keys:
            by_id = [
                np.mean([r[metric] for r in events if r["id"] == pid]) for pid in ids
            ]
            arr = np.array(by_id)
            lo, hi = np.quantile(arr[draws].mean(axis=1), [0.025, 0.975])
            summary.append(
                dict(
                    cohort=cohort,
                    start=start,
                    metric=metric,
                    prompts=len(ids),
                    events=len(events),
                    mean=arr.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    event_min=min(r[metric] for r in events),
                    negative_events=sum(r[metric] < 0 for r in events),
                    negative_below_tolerance=sum(r[metric] < -1e-7 for r in events),
                )
            )
    for name, data in (
        ("diversity-events.csv", rows),
        ("diversity-summary.csv", summary),
    ):
        with (output / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)


def main(heldout):
    if heldout:
        folder = PROJECT / "heldout-eval"
        prompts = json.loads(
            (folder / "prompts_heldout.json").read_text(encoding="utf-8")
        )
        rows = read_run("heldout_50", folder / "deep/output", prompts, "capped", 0.5)
        output = folder / "output"
    else:
        prompts = json.loads(
            (PROJECT / "segment-diagnostic/prompts.json").read_text(encoding="utf-8")
        )
        rows = []
        for cohort, run, seed_base, method, weight in (
            ("development_50", "paired", 24000, "capped", 0.5),
            ("development_50", "replicate", 34000, "capped", 0.5),
            ("first_seed_15", "weight-015", 24000, "capped_015", 0.15),
        ):
            seeded = [dict(p, seed=seed_base + p["id"]) for p in prompts]
            rows.extend(
                read_run(
                    cohort,
                    PROJECT / "quota-study" / run / "output",
                    seeded,
                    method,
                    weight,
                )
            )
        output = OUT
    save_tables(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout", action="store_true")
    main(parser.parse_args().heldout)
