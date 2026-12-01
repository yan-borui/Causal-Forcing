"""Describe the selected prompts in the original benchmark and the two-seed long runs."""

import csv
import json

import numpy as np

from quota_effects import PROJECT, save


def read_rows(filename):
    with filename.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def short_video_development_coverage(ids):
    original = read_rows(PROJECT / "results/per-prompt.csv")
    all_ids = {int(r["prompt_id"]) for r in original}
    if len(original) != 100 or all_ids != set(range(1, 101)) or not ids <= all_ids:
        raise ValueError("Unexpected benchmark prompt identities")
    comparisons = [
        ("reference_causal_forcing", "reference_self_forcing"),
        ("generated_causal_forcing", "generated_self_forcing"),
        ("generated_causal_forcing", "reference_causal_forcing"),
        ("generated_self_forcing", "reference_self_forcing"),
    ]
    rows = []
    for label, group in (
        ("all", all_ids),
        ("development", ids),
        ("remaining", all_ids - ids),
    ):
        for left, right in comparisons:
            pairs = np.array(
                [
                    [int(r[left]), int(r[right])]
                    for r in original
                    if int(r["prompt_id"]) in group
                ]
            )
            if not np.isin(pairs, [0, 1]).all():
                raise ValueError("Expected binary Dynamic Degree outcomes")
            a, b = pairs.T
            rows.append(
                dict(
                    prompt_set=label,
                    n=len(pairs),
                    left=left,
                    right=right,
                    left_pass=a.sum(),
                    right_pass=b.sum(),
                    both=(a * b).sum(),
                    left_only=((a == 1) & (b == 0)).sum(),
                    right_only=((a == 0) & (b == 1)).sum(),
                    neither=((a == 0) & (b == 0)).sum(),
                )
            )
    save("short-video-prompt-coverage.csv", rows)


def long_video_paired_sensitivity(ids):
    tail = [
        r
        for r in read_rows(PROJECT / "sliding-baseline/output/paired-segments.csv")
        if int(r["start"]) == 20
    ]
    scores = {(int(r["id"]), int(r["seed"]), r["method"]): r for r in tail}
    if len(tail) != len(scores) or set(r[0] for r in scores) != ids:
        raise ValueError("Expected one paired score per prompt, seed and method")
    ordered = sorted(ids)
    comparisons = [
        ("capped", "causal_sliding"),
        ("capped", "attention"),
        ("capped", "mixture"),
        ("attention", "causal_sliding"),
    ]
    rows, prompts = [], []
    for method, reference in comparisons:
        for metric in ("subject_pct", "musiq", "flow_top5_px"):
            differences = np.array(
                [
                    [
                        float(scores[pid, b + pid, method][metric])
                        - float(scores[pid, b + pid, reference][metric])
                        for b in (24000, 34000)
                    ]
                    for pid in ordered
                ]
            )
            if not np.isfinite(differences).all():
                raise ValueError("Missing a paired measurement")
            mean_prompt = differences.mean(axis=1)
            n = len(mean_prompt)
            omit_one = (mean_prompt.sum() - mean_prompt) / (n - 1)
            for pid, pair, mean, omitted in zip(
                ordered, differences, mean_prompt, omit_one
            ):
                prompts.append(
                    dict(
                        id=pid,
                        method=method,
                        reference=reference,
                        metric=metric,
                        seed1=pair[0],
                        seed2=pair[1],
                        prompt_mean=mean,
                        mean_without_prompt=omitted,
                    )
                )
            rows.append(
                dict(
                    method=method,
                    reference=reference,
                    metric=metric,
                    n_prompts=n,
                    seed1=differences[:, 0].mean(),
                    seed2=differences[:, 1].mean(),
                    mean=mean_prompt.mean(),
                    median=np.median(mean_prompt),
                    positive_prompts=int((mean_prompt > 0).sum()),
                    positive_both=int((differences > 0).all(axis=1).sum()),
                    negative_both=int((differences < 0).all(axis=1).sum()),
                    opposite=int((differences[:, 0] * differences[:, 1] < 0).sum()),
                    min_mean_without_one=omit_one.min(),
                    max_mean_without_one=omit_one.max(),
                    best_prompt=ordered[np.argmax(mean_prompt)],
                    worst_prompt=ordered[np.argmin(mean_prompt)],
                )
            )
    save("long-video-seed-sensitivity.csv", rows)
    save("long-video-effects-by-prompt.csv", prompts)


if __name__ == "__main__":
    prompts = json.loads(
        (PROJECT / "segment-diagnostic/prompts.json").read_text(encoding="utf-8")
    )
    ids = {p["id"] for p in prompts}
    short_video_development_coverage(ids)
    long_video_paired_sensitivity(ids)
