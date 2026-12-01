"""Estimate how prompt selection and multiple comparisons affect the layer ablations."""

import csv
import json
from itertools import combinations, product
from math import comb

import numpy as np

from layer_effects import score
from quota_effects import PROJECT, save


ARMS = ("starve_shallow", "starve_mid", "starve_deep")
METRICS = ("subject_pp", "musiq", "flow")
NATIVE = "attention"
STUDY = PROJECT / "layer-budget-study"


def read_json(file):
    return json.loads(file.read_text(encoding="utf-8"))


def read_pairs():
    prompts = read_json(PROJECT / "segment-diagnostic/prompts.json")
    ids = [r["id"] for r in prompts]
    if len(set(ids)) != 12 or len(prompts) != 12:
        raise ValueError("Expected the original twelve distinct development prompts")
    configs = read_json(STUDY / "allocations-A.json")
    for index, arm in enumerate(ARMS):
        expected = [1560 if layer // 10 == index else 3120 for layer in range(30)]
        if configs[arm] != dict(history=expected, sinks=[10] * 30):
            raise ValueError(f"Unmatched intervention for {arm}")
    with (STUDY / "output/per-prompt-tail.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        original = {
            (r["method"], int(r["id"]), int(r["seed"])): [float(r[k]) for k in METRICS]
            for r in csv.DictReader(stream)
            if r["sample"] == "seed1"
        }
    tails = {arm: [] for arm in ARMS}
    temporal = {arm: [] for arm in ARMS}
    for prompt in prompts:
        pid, seed = prompt["id"], prompt["seed"]
        for arm in (NATIVE, *ARMS):
            folder = (
                PROJECT / "segment-diagnostic" if arm == NATIVE else STUDY
            ) / "output"
            stem = f"{pid:03d}-{arm}.json"
            meta = read_json(folder / "meta" / stem)
            if (meta["id"], meta["seed"], meta["method"], meta["frames"]) != (
                pid,
                seed,
                arm,
                489,
            ):
                raise ValueError(f"Unpaired generation metadata for {stem}")
            values = np.asarray(score(folder, arm, pid, seed))
            record = read_json(folder / "scores/quality" / stem)
            frames = np.asarray(record["musiq"], dtype=float)
            if (
                frames.shape != (480,)
                or not np.isfinite(frames).all()
                or not np.allclose(
                    frames.reshape(3, 160).mean(axis=1),
                    [s["musiq"] for s in record["segments"]],
                    atol=2e-5,
                    rtol=0,
                )
            ):
                raise ValueError(f"Invalid frame-level MUSIQ for {stem}")
            if arm == NATIVE:
                ref_values, ref_frames, ref_noise = (
                    values,
                    frames,
                    meta["initial_noise_sample"],
                )
                continue
            delta = values - ref_values
            if meta["initial_noise_sample"] != ref_noise or not np.allclose(
                delta, original[arm, pid, seed], atol=1e-9, rtol=0
            ):
                raise ValueError(
                    f"Baseline noise or archived tail contrast differs for {stem}"
                )
            tails[arm].append(delta)
            temporal[arm].append((frames - ref_frames).reshape(6, 80).mean(axis=1))
    return (
        prompts,
        {arm: np.stack(tails[arm]) for arm in ARMS},
        {arm: np.stack(temporal[arm]) for arm in ARMS},
    )


def describe(differences, signs, ids):
    n = len(differences)
    negative = int(np.count_nonzero(differences < 0))
    positive = int(np.count_nonzero(differences > 0))
    n_nonzero = negative + positive
    tail = sum(comb(n_nonzero, i) for i in range(min(negative, positive) + 1))
    sign_p = min(1.0, 2 * tail / 2**n_nonzero)
    total = differences.sum()
    null_sums = np.abs(signs @ differences)
    flip_p = np.mean(
        (null_sums > abs(total))
        | np.isclose(null_sums, abs(total), rtol=1e-13, atol=1e-12)
    )
    leave_one = (total - differences) / (n - 1)
    leave_two = [
        (total - differences[i] - differences[j]) / (n - 2)
        for i, j in combinations(range(n), 2)
    ]
    return dict(
        n=n,
        mean=differences.mean(),
        median=np.median(differences),
        negative=negative,
        zero=n - n_nonzero,
        positive=positive,
        sign_p=sign_p,
        flip_p=flip_p,
        loo_min=leave_one.min(),
        loo_max=leave_one.max(),
        leave_two_min=min(leave_two),
        leave_two_max=max(leave_two),
        leave_two_negative=sum(x < 0 for x in leave_two),
        lowest_id=ids[int(differences.argmin())],
        highest_id=ids[int(differences.argmax())],
    )


def adjust_family(rows, label):
    for field in ("sign_p", "flip_p"):
        previous = 0.0
        for index, row in enumerate(sorted(rows, key=lambda r: r[field])):
            previous = min(1.0, max(previous, (len(rows) - index) * row[field]))
            row[f"{field}_holm_{label}"] = previous


def main():
    prompts, tails, windows = read_pairs()
    ids = [r["id"] for r in prompts]
    signs = np.asarray(list(product((-1, 1), repeat=len(ids))), dtype=float)
    rows = [
        dict(
            method=arm,
            reference=NATIVE,
            metric=metric,
            **describe(tails[arm][:, k], signs, ids),
        )
        for k, metric in enumerate(METRICS)
        for arm in ARMS
    ]
    for metric in METRICS:
        adjust_family([r for r in rows if r["metric"] == metric], "three")
    adjust_family(rows, "nine")
    save("layer-robustness.csv", rows)
    pairwise = [
        dict(
            method=a,
            reference=b,
            metric="musiq",
            **describe(tails[a][:, 1] - tails[b][:, 1], signs, ids),
        )
        for a, b in combinations(ARMS, 2)
    ]
    adjust_family(pairwise, "three")
    save("layer-pairwise-quality.csv", pairwise)
    timeline, summary = [], []
    for arm in ARMS:
        for k in range(6):
            window = dict(
                method=arm, reference=NATIVE, start_s=5 * k, end_s=5 * (k + 1)
            )
            d = windows[arm][:, k]
            summary.append(
                dict(
                    **window,
                    n=len(d),
                    mean=d.mean(),
                    median=np.median(d),
                    negative=int(np.count_nonzero(d < 0)),
                    min=d.min(),
                    max=d.max(),
                )
            )
            for prompt, diff in zip(prompts, d):
                timeline.append(
                    dict(**window, id=prompt["id"], seed=prompt["seed"], musiq=diff)
                )
    save("layer-quality-windows.csv", summary)
    save("layer-quality-windows-by-prompt.csv", timeline)


if __name__ == "__main__":
    main()
