"""Compare four paired Dynamic Degree decisions on the 100 author-provided prompts."""

import csv
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parents[1] / "results"
STATES = ("neither", "causal_only", "self_only", "both")


def load_decisions():
    prompts = [
        line.strip()
        for line in (RESULTS / "text_align.txt")
        .read_text(encoding="utf-8-sig")
        .splitlines()
        if line.strip()
    ]
    with (RESULTS / "per-prompt.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (
        len(prompts) != 100
        or len(set(prompts)) != 100
        or [r["prompt"] for r in rows] != prompts
    ):
        raise ValueError("Expected the 100 original prompts in the archived order")
    if [int(r["prompt_id"]) for r in rows] != list(range(1, 101)):
        raise ValueError("Prompt numbers do not match the original manifest")
    decisions = {}
    for source in ("reference", "generated"):
        for model in ("causal_forcing", "self_forcing"):
            values = [r[f"{source}_{model}"] for r in rows]
            if not set(values) <= {"0", "1"}:
                raise ValueError(
                    f"Invalid Dynamic Degree decision for {source}/{model}"
                )
            decisions[source, model] = np.array(values, dtype=np.int8)
    return decisions


def write_contrasts(reference_causal, reference_self, generated_causal, generated_self):
    reference_gap = reference_causal - reference_self
    generated_gap = generated_causal - generated_self
    comparisons = {
        "causal_generated_minus_reference": generated_causal - reference_causal,
        "self_generated_minus_reference": generated_self - reference_self,
        "causal_minus_self_reference": reference_gap,
        "causal_minus_self_generated": generated_gap,
        "change_in_causal_minus_self": generated_gap - reference_gap,
    }
    n = len(reference_gap)
    draws = np.random.default_rng(20261130).integers(0, n, size=(20000, n))
    with (RESULTS / "short-paired-contrasts.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "comparison",
                "n_prompts",
                "minus_two",
                "minus_one",
                "unchanged",
                "plus_one",
                "plus_two",
                "delta_pp",
                "ci_low_pp",
                "ci_high_pp",
            ]
        )
        for name, differences in comparisons.items():
            bootstrap = differences[draws].sum(axis=1) * (100 / n)
            low, high = np.quantile(bootstrap, [0.025, 0.975])
            counts = [np.count_nonzero(differences == value) for value in range(-2, 3)]
            writer.writerow(
                [name, n, *counts, differences.sum() * (100 / n), low, high]
            )


def main():
    decisions = load_decisions()
    reference_causal, reference_self = (
        decisions["reference", model] for model in ("causal_forcing", "self_forcing")
    )
    generated_causal, generated_self = (
        decisions["generated", model] for model in ("causal_forcing", "self_forcing")
    )
    # State index corresponds to neither (0), Causal only (1), Self only (2), or both (3).
    reference_state = reference_causal + 2 * reference_self
    generated_state = generated_causal + 2 * generated_self
    joint = np.zeros((4, 4), dtype=int)
    np.add.at(joint, (reference_state, generated_state), 1)
    with (RESULTS / "short-state-transitions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["reference_state", *("generated_" + name for name in STATES), "total"]
        )
        for name, counts in zip(STATES, joint):
            writer.writerow([name, *counts, counts.sum()])
    write_contrasts(reference_causal, reference_self, generated_causal, generated_self)
    print(f"Paired four Dynamic Degree decisions for {joint.sum()} original prompts.")


if __name__ == "__main__":
    main()
