"""Within-prompt contrasts among completed layer interventions on development seed 1."""

import json

import numpy as np

from quota_effects import PROJECT, save


METRICS = [
    ("subject", "subject", 100),
    ("quality", "musiq", 1),
    ("motion", "flow_top5_px", 1),
]
CONTRASTS = {
    "starve_shallow_minus_mid": {"starve_shallow": 1, "starve_mid": -1},
    "starve_shallow_minus_deep": {"starve_shallow": 1, "starve_deep": -1},
    "restore_shallow_1560_to_3120_at_default_deep": {
        "attention": 1,
        "starve_shallow": -1,
    },
    "extend_shallow_3120_to_4680_at_half_deep": {"alloc_causal": 1, "starve_deep": -1},
    "departure_from_additive_linear_transfer": {
        "alloc_causal": 1,
        "attention": -1,
        "starve_deep": -1,
        "starve_shallow": 1,
    },
    "mid_deep_interaction": {
        "hybrid_mid_deep": 1,
        "hybrid_mid_only": -1,
        "hybrid_deep_only": -1,
        "attention": 1,
    },
    "pure_shallow_given_capped_mid_deep": {"hybrid_mid_deep": 1, "capped": -1},
}


def score(folder, arm, pid, seed):
    values = []
    for metric, key, scale in METRICS:
        file = folder / "scores" / metric / f"{pid:03d}-{arm}.json"
        row = json.loads(file.read_text())
        if (row["id"], row["method"]) != (pid, arm) or row.get("seed", seed) != seed:
            raise ValueError(f"Score identity mismatch in {file}")
        values.append(row["segments"][2][key] * scale)
    return values


def main():
    prompts = json.loads(
        (PROJECT / "segment-diagnostic/prompts.json").read_text(encoding="utf-8")
    )
    configs = {
        arm: allocation
        for stage in "AB"
        for arm, allocation in json.loads(
            (PROJECT / f"layer-budget-study/allocations-{stage}.json").read_text()
        ).items()
    }
    for name, shallow, deep in [
        ("starve_deep", 3120, 1560),
        ("alloc_causal", 4680, 1560),
    ]:
        if configs[name] != {
            "history": [shallow] * 10 + [3120] * 10 + [deep] * 10,
            "sinks": [10] * 30,
        }:
            raise ValueError(
                "The conditional shallow-budget contrast requires matched middle and deep budgets"
            )
    raw = []
    for p in prompts:
        arms = {arm for weights in CONTRASTS.values() for arm in weights}
        values = {}
        for arm in sorted(arms):
            if arm in configs:
                folder = PROJECT / "layer-budget-study/output"
            elif arm.startswith("hybrid"):
                folder = PROJECT / "hybrid-study/output"
            elif arm == "capped":
                folder = PROJECT / "quota-study/paired/output"
            else:
                folder = PROJECT / "segment-diagnostic/output"
            meta = json.loads(
                (folder / "meta" / f"{p['id']:03d}-{arm}.json").read_text()
            )
            if (
                meta["seed"] != p["seed"]
                or meta["id"] != p["id"]
                or meta["method"] != arm
            ):
                raise ValueError("Unpaired generation metadata")
            values[arm] = np.array(score(folder, arm, p["id"], p["seed"]))
        for name, weights in CONTRASTS.items():
            delta = sum(w * values[arm] for arm, w in weights.items())
            raw.append(
                dict(
                    id=p["id"],
                    label=p["label"],
                    seed=p["seed"],
                    contrast=name,
                    subject_pp=delta[0],
                    musiq=delta[1],
                    flow_px=delta[2],
                )
            )
    save("layer-by-prompt.csv", raw)
    n = len(prompts)
    indices = np.random.default_rng(20261130).integers(0, n, (20000, n))
    results = []
    for name in CONTRASTS:
        for key in ("subject_pp", "musiq", "flow_px"):
            d = np.array([r[key] for r in raw if r["contrast"] == name])
            samples = d[indices].mean(axis=1)
            lo, hi = np.quantile(samples, [0.025, 0.975])
            leave_one = (d.sum() - d) / (n - 1)
            results.append(
                dict(
                    contrast=name,
                    metric=key,
                    n=n,
                    mean=d.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    median=np.median(d),
                    positive=int((d > 0).sum()),
                    loo_min=leave_one.min(),
                    loo_max=leave_one.max(),
                )
            )
    save("layer-contrasts.csv", results)


if __name__ == "__main__":
    main()
