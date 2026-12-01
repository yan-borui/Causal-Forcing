"""Compare the first five seconds with the last ten using archived per-frame scores."""

import json
from itertools import combinations

import numpy as np

from quota_effects import PROJECT, save


OFFICIAL = "causal_official_long"
NATIVE = "attention"
METHODS = (OFFICIAL, "causal_sliding", NATIVE, "mixture", "capped")
METRICS = ("musiq", "flow_top5_px", "global_anchor_pct")
CONTRASTS = (
    (NATIVE, OFFICIAL),
    ("causal_sliding", OFFICIAL),
    ("capped", OFFICIAL),
    (NATIVE, "causal_sliding"),
    ("capped", NATIVE),
)


def source(method, pid, seed):
    if method in (OFFICIAL, "causal_sliding"):
        folder = "official-long" if method == OFFICIAL else "sliding-baseline"
        return PROJECT / folder / "output", str(seed)
    if seed >= 34000:
        folder = "quota-study/replicate"
    elif method == "capped":
        folder = "quota-study/paired"
    else:
        folder = "segment-diagnostic"
    return PROJECT / folder / "output", f"{pid:03d}-{method}"


def read_metrics(method, pid, seed):
    folder, stem = source(method, pid, seed)
    meta = json.loads((folder / "meta" / f"{stem}.json").read_text(encoding="utf-8"))
    if (meta["id"], meta["seed"], meta["method"], meta["frames"]) != (
        pid,
        seed,
        method,
        489,
    ):
        raise ValueError(f"Video identity differs for {seed} {method}")
    values = {}
    for kind, key in (
        ("quality", "musiq"),
        ("motion", "flow_top5_px"),
        ("subject", "global_anchor"),
    ):
        item = json.loads(
            (folder / "scores" / kind / f"{stem}.json").read_text(encoding="utf-8")
        )
        if (item["id"], item["method"]) != (pid, method):
            raise ValueError(f"Score identity differs for {seed} {method} {kind}")
        array = np.asarray(item[key], dtype=float)
        if key == "flow_top5_px":
            if array.shape != (3, 79):
                raise ValueError(f"Unexpected flow sampling in {stem}")
            # Sampled pairs start at decoded frames 0,2,...,76 (both ends <80).
            early, late = array[0, :39], array[2]
        else:
            if array.shape != (480,):
                raise ValueError(f"Unexpected decoded window in {stem} {kind}")
            early, late = array[:80], array[320:480]
        late_mean = item["segments"][2][key]
        if not np.isfinite(array).all() or not np.isclose(
            late.mean(), late_mean, atol=1e-5
        ):
            raise ValueError(f"Segment summary differs for {stem} {kind}")
        scale = 100 if key == "global_anchor" else 1
        dest = "global_anchor_pct" if key == "global_anchor" else key
        values[dest] = np.array([early.mean(), late.mean()]) * scale
    return values


def main():
    prompts = json.loads(
        (PROJECT / "segment-diagnostic/prompts.json").read_text(encoding="utf-8")
    )
    recordings, rows, by_method = {}, [], []
    for prompt in prompts:
        pid = prompt["id"]
        for offset in (24000, 34000):
            seed = offset + pid
            for method in METHODS:
                values = read_metrics(method, pid, seed)
                recordings[pid, seed, method] = values
                for index, window in enumerate(("0-5", "20-30")):
                    rows.append(
                        dict(
                            id=pid,
                            seed=seed,
                            method=method,
                            window=window,
                            **{k: v[index] for k, v in values.items()},
                        )
                    )
    save("prefix-and-tail-by-video.csv", rows)
    for method in METHODS:
        for window in ("0-5", "20-30"):
            subset = [r for r in rows if (r["method"], r["window"]) == (method, window)]
            by_method.append(
                dict(
                    method=method,
                    window=window,
                    n=len(subset),
                    **{k: np.mean([r[k] for r in subset]) for k in METRICS},
                )
            )
    save("prefix-and-tail-means.csv", by_method)

    prompt_ids = [p["id"] for p in prompts]
    draws = np.random.default_rng(20261130).integers(
        0, len(prompts), size=(20000, len(prompts))
    )
    estimates = []
    for method, reference in CONTRASTS:
        for metric in METRICS:
            per_prompt = []
            for pid in prompt_ids:
                contrasts = [
                    recordings[pid, base + pid, method][metric]
                    - recordings[pid, base + pid, reference][metric]
                    for base in (24000, 34000)
                ]
                early, late = np.mean(contrasts, axis=0)
                per_prompt.append([early, late, late - early])
            sample = np.asarray(per_prompt)
            limits = np.quantile(sample[draws].mean(axis=1), [0.025, 0.975], axis=0)
            for i, window in enumerate(("0-5", "20-30", "change_in_difference")):
                estimates.append(
                    dict(
                        method=method,
                        reference=reference,
                        metric=metric,
                        comparison=window,
                        mean=sample[:, i].mean(),
                        ci_low=limits[0, i],
                        ci_high=limits[1, i],
                        n_prompts=len(sample),
                        positive=int(np.sum(sample[:, i] > 0)),
                    )
                )
    save("prefix-and-tail-contrasts.csv", estimates)

    diagnostics = []
    for metric in METRICS:
        for method, reference in combinations(METHODS[1:], 2):
            absolute = [
                abs(
                    recordings[pid, base + pid, method][metric][0]
                    - recordings[pid, base + pid, reference][metric][0]
                )
                for pid in prompt_ids
                for base in (24000, 34000)
            ]
            diagnostics.append(
                dict(
                    method=method,
                    reference=reference,
                    metric=metric,
                    mean_abs=np.mean(absolute),
                    max_abs=max(absolute),
                )
            )
    save("same-weight-prefix-differences.csv", diagnostics)


if __name__ == "__main__":
    main()
