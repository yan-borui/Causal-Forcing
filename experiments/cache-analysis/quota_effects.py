"""Measure same-cache seat redistribution from the two archived capped runs."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = HERE / "output"
BUDGET = 3120


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def effective(histogram):
    return BUDGET**2 / (histogram @ histogram)


def measure(event):
    # Histograms share a candidate trajectory, eligibility filter and source IDs.
    frames = np.array(event["frames"], dtype=int)
    additive = dict(event["additive_frames"])
    raw = np.array([additive.get(f, 0) for f in frames[:, 0]])
    actual = frames[:, 2]
    native = frames[:, 3]
    cap = native.max()
    if (
        event["selected"] != BUDGET
        or any(x.sum() != BUDGET for x in (raw, actual, native))
        or cap != event["native_cap"]
        or actual.max() > cap
    ):
        raise ValueError("Incompatible selection histograms")
    excess = int(np.maximum(0, raw - cap).sum())
    displaced = int(np.maximum(0, raw - actual).sum())
    raw_prefix = np.sort(raw)[::-1].cumsum()
    capped_prefix = np.sort(actual)[::-1].cumsum()
    sum_square_reduction = int(raw @ raw - actual @ actual)
    full, remainder = divmod(BUDGET, int(cap))
    newly_covered = (raw == 0) & (actual > 0)
    return dict(
        binding=int(excess > 0),
        excess_slots=excess,
        reassigned_by_frame=displaced,
        above_minimum=displaced - excess,
        cap_slots=cap,
        raw_effective=effective(raw),
        capped_effective=effective(actual),
        native_effective=effective(native),
        effective_gain=effective(actual) - effective(raw),
        lower_than_native=int(effective(actual) < effective(native)),
        effective_decreases=int(effective(actual) < effective(raw)),
        concentration_prefix_violations=int(np.sum(capped_prefix > raw_prefix)),
        square_sum_reduction=sum_square_reduction,
        minimum_reduction_met=int(sum_square_reduction >= 2 * excess),
        strict_spread_if_binding=int(excess > 0 and sum_square_reduction > 0),
        cap_implied_min_effective=BUDGET**2 / (full * int(cap) ** 2 + remainder**2),
        raw_sources=int(np.count_nonzero(raw)),
        capped_sources=int(np.count_nonzero(actual)),
        new_sources=int(newly_covered.sum()),
        lost_sources=int(np.sum((raw > 0) & (actual == 0))),
        slots_to_new_sources=int(actual[newly_covered].sum()),
        raw_top3_share=raw_prefix[2] / BUDGET,
        capped_top3_share=capped_prefix[2] / BUDGET,
    )


def decompose(per_window, cases):
    results = []
    for run, offset in [("paired", 24000), ("replicate", 34000)]:
        with (PROJECT / "quota-study" / run / "output/per_prompt.csv").open(
            encoding="utf-8"
        ) as stream:
            index = {
                (int(r["id"]), int(r["window"]) * 10, r["method"]): r
                for r in csv.DictReader(stream)
            }
        for r in per_window:
            pid, start = r["id"], r["start"]
            if r["seed"] != offset + pid:
                continue
            cap, mix, native = (
                index[pid, start, arm] for arm in ("capped", "mixture", "attention")
            )
            if not np.isclose(float(cap["effective"]), r["capped_effective"]) or any(
                int(row["seed"]) != r["seed"] for row in (cap, mix, native)
            ):
                raise ValueError("Unmatched state and trajectory summaries")
            comparisons = [
                (
                    "capped_minus_mixture",
                    r["capped_effective"],
                    r["raw_effective"],
                    float(mix["effective"]),
                ),
                (
                    "capped_minus_attention",
                    r["capped_effective"],
                    r["native_effective"],
                    float(native["effective"]),
                ),
                (
                    "mixture_minus_attention",
                    float(mix["effective"]),
                    float(mix["samecache_native_effective"]),
                    float(native["effective"]),
                ),
            ]
            for name, selected, counterfactual, baseline in comparisons:
                results.append(
                    dict(
                        id=pid,
                        seed=r["seed"],
                        start=start,
                        contrast=name,
                        total=selected - baseline,
                        within_state=selected - counterfactual,
                        state_difference=counterfactual - baseline,
                    )
                )
    save("coverage-by-video.csv", results)
    n = len(cases)
    draws = np.random.default_rng(20261130).integers(0, n, (20000, n))
    summary = []
    for start in (0, 10, 20):
        for name in (
            "capped_minus_mixture",
            "capped_minus_attention",
            "mixture_minus_attention",
        ):
            rows = [r for r in results if r["contrast"] == name and r["start"] == start]
            if len(rows) != 2 * n:
                raise ValueError("Expected both seeds for every prompt")
            for key in ("total", "within_state", "state_difference"):
                prompt = np.array(
                    [
                        np.mean([r[key] for r in rows if r["id"] == case["id"]])
                        for case in cases
                    ]
                )
                low, high = np.quantile(prompt[draws].mean(axis=1), [0.025, 0.975])
                summary.append(
                    dict(
                        start=start,
                        contrast=name,
                        term=key,
                        mean=prompt.mean(),
                        ci_low=low,
                        ci_high=high,
                        positive=int((prompt > 0).sum()),
                    )
                )
    save("coverage-decomposition.csv", summary)


def main():
    cases = json.loads(
        (PROJECT / "segment-diagnostic/prompts.json").read_text(encoding="utf-8")
    )
    per_window, all_events = [], []
    totals = defaultdict(int)
    for run, offset in [("paired", 24000), ("replicate", 34000)]:
        folder = PROJECT / "quota-study" / run / "output"
        for case in cases:
            pid = case["id"]
            stem = f"{pid:03d}-capped"
            meta = json.loads((folder / "meta" / (stem + ".json")).read_text())
            if (meta["seed"], meta["id"], meta["events"]) != (offset + pid, pid, 510):
                raise ValueError(f"Unexpected trajectory {stem}")
            for key, value in meta["policy"].items():
                totals[key] += value
            grouped = defaultdict(list)
            seen = set()
            with gzip.open(folder / "traces" / (stem + ".jsonl.gz"), "rt") as stream:
                for line in stream:
                    event = json.loads(line)
                    layer, q = event["layer"], event["query"]
                    window = max(0, 4 * q - 3) // 160
                    seen.add((layer, q))
                    data = measure(event)
                    grouped[window].append(data)
                    all_events.append(
                        dict(
                            id=pid,
                            seed=offset + pid,
                            layer=layer,
                            query=q,
                            start=10 * window,
                            **data,
                        )
                    )
            if (
                seen != {(l, q) for l in (0, 14, 29) for q in range(21, 123, 6)}
                or sum(map(len, grouped.values())) != 51
            ):
                raise ValueError(f"Incomplete or repeated records in {stem}")
            for window, rows in sorted(grouped.items()):
                means = {key: np.mean([r[key] for r in rows]) for key in rows[0]}
                per_window.append(
                    dict(
                        id=pid,
                        seed=offset + pid,
                        start=window * 10,
                        n_events=len(rows),
                        **means,
                    )
                )
    save("quota-events.csv", all_events)
    save("quota-by-video.csv", per_window)
    decompose(per_window, cases)
    with (OUT / "quota-counts.json").open("w", encoding="utf-8") as stream:
        json.dump(
            dict(
                all_layers=dict(totals),
                traced_events=len(all_events),
                excess_equals_displaced=sum(
                    r["above_minimum"] == 0 for r in all_events
                ),
                extra_frame_reassignments=sum(r["above_minimum"] for r in all_events),
                effective_decreases=sum(r["effective_decreases"] for r in all_events),
                prefix_violations=sum(
                    r["concentration_prefix_violations"] for r in all_events
                ),
                recorded_binding=sum(r["binding"] for r in all_events),
                strict_spread_when_binding=sum(
                    r["strict_spread_if_binding"] for r in all_events
                ),
                recorded_source_losses=sum(r["lost_sources"] for r in all_events),
            ),
            stream,
            indent=2,
        )


if __name__ == "__main__":
    main()
