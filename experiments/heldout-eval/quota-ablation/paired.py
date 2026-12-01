"""Rebuild the three paired contrasts for the additional uncapped mixture arm."""

import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent
sys.path.insert(0, str(REFERENCE))
from summarize import METRICS, read


def write_csv(filename, rows):
    target = HERE / "output" / filename
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    prompts = read(REFERENCE / "prompts_heldout.json")
    if len(prompts) != 20 or len({p["id"] for p in prompts}) != 20:
        raise ValueError("Expected the 20 original paired prompts")
    methods = ("attention", "mixture", "capped")
    scores = {m: np.empty((len(prompts), 3, len(METRICS))) for m in methods}
    for i, prompt in enumerate(prompts):
        pid, seed = prompt["id"], prompt["seed"]
        pair = read(HERE / "output/meta" / f"{pid:03d}-pair.json")
        check = dict(prefix_equal=True, noise_sample_equal=True)
        if (pair["id"], pair["seed"], pair["checked"]) != (
            pid,
            seed,
            dict(attention=check, capped=check),
        ):
            raise ValueError(f"Unmatched initial state for prompt {pid}")
        for method in methods:
            run = HERE if method == "mixture" else REFERENCE
            for k, (stage, key, _, scale) in enumerate(METRICS):
                score = read(run / "output/scores" / stage / f"{pid:03d}-{method}.json")
                if (
                    score["id"],
                    score["seed"],
                    score["method"],
                    len(score["segments"]),
                ) != (pid, seed, method, 3):
                    raise ValueError(f"Incompatible {stage} score for {pid}/{method}")
                scores[method][i, :, k] = [scale * s[key] for s in score["segments"]]
    if not all(np.isfinite(x).all() for x in scores.values()):
        raise ValueError("Nonfinite metric value")
    draws = np.random.default_rng(20261130).integers(
        0, len(prompts), (20000, len(prompts))
    )
    pairs, summary = [], []
    for method, reference in [
        ("capped", "mixture"),
        ("mixture", "attention"),
        ("capped", "attention"),
    ]:
        delta = scores[method] - scores[reference]
        for window, start in enumerate((0, 10, 20)):
            for k, (_, _, metric, _) in enumerate(METRICS):
                values = delta[:, window, k]
                ident = dict(
                    method=method,
                    reference=reference,
                    start=start,
                    end=start + 10,
                    metric=metric,
                )
                for prompt, change in zip(prompts, values):
                    pairs.append(
                        dict(
                            id=prompt["id"],
                            seed=prompt["seed"],
                            **ident,
                            delta=float(change),
                        )
                    )
                low, high = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
                summary.append(
                    dict(
                        **ident,
                        n=len(values),
                        delta=values.mean(),
                        ci_low=low,
                        ci_high=high,
                        positive=int((values > 0).sum()),
                        negative=int((values < 0).sum()),
                        ties=int((values == 0).sum()),
                    )
                )
    write_csv("per-prompt-differences.csv", pairs)
    write_csv("paired-differences.csv", summary)


if __name__ == "__main__":
    main()
