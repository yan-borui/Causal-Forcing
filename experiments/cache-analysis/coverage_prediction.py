"""Relate matched capped-versus-additive cache changes to late subject consistency."""

import csv
import json

import numpy as np

from quota_effects import OUT, PROJECT, save


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def matched():
    prompt_list = json.loads(
        (PROJECT / "segment-diagnostic/prompts.json").read_text(encoding="utf-8")
    )
    prompts = [r["id"] for r in prompt_list]
    cases = [(pid, base + pid) for pid in prompts for base in (24000, 34000)]
    local = {
        (int(r["id"]), int(r["seed"]), int(r["start"])): r
        for r in rows(OUT / "quota-by-video.csv")
    }
    scores = {
        (int(r["id"]), int(r["seed"]), int(r["start"]), r["method"]): float(
            r["subject_pct"]
        )
        for r in rows(PROJECT / "sliding-baseline/output/paired-segments.csv")
    }
    expected = {(pid, seed, start) for pid, seed in cases for start in (0, 10, 20)}
    if len(set(cases)) != 24 or set(local) != expected:
        raise ValueError("Missing a matched two-seed cache trajectory")
    observations = []
    for pid, seed in cases:
        record = dict(id=pid, seed=seed)
        for start, events, label in ((10, 18, "mid"), (20, 21, "tail")):
            cache = local[pid, seed, start]
            gain = float(cache["effective_gain"])
            if int(cache["n_events"]) != events or not np.isclose(
                gain, float(cache["capped_effective"]) - float(cache["raw_effective"])
            ):
                raise ValueError(
                    f"Inconsistent history histogram for {pid}, {seed}, {start}"
                )
            record[f"coverage_{label}"] = gain
            record[f"raw_{label}"] = float(cache["raw_effective"])
            record[f"capped_{label}"] = float(cache["capped_effective"])
            record[f"subject_{label}"] = (
                scores[pid, seed, start, "capped"] - scores[pid, seed, start, "mixture"]
            )
        observations.append(record)
    return observations


def ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    average_ranks = counts.cumsum() - (counts - 1) / 2
    return average_ranks[inverse]


def association(observations):
    result, components = [], []
    subject = np.array([r["subject_tail"] for r in observations]).reshape(-1, 2)
    for window in ("mid", "tail"):
        coverage = np.array([r[f"coverage_{window}"] for r in observations]).reshape(
            -1, 2
        )
        levels = (
            ("prompt_means", coverage.mean(axis=1), subject.mean(axis=1)),
            (
                "seed2_minus_seed1",
                coverage[:, 1] - coverage[:, 0],
                subject[:, 1] - subject[:, 0],
            ),
            ("seed1", coverage[:, 0], subject[:, 0]),
            ("seed2", coverage[:, 1], subject[:, 1]),
        )
        for level, x, y in levels:
            rho = np.corrcoef(ranks(x), ranks(y))[0, 1]
            keep_one_out = [
                np.corrcoef(ranks(np.delete(x, i)), ranks(np.delete(y, i)))[0, 1]
                for i in range(len(x))
            ]
            result.append(
                dict(
                    cache_window=window,
                    comparison=level,
                    n_prompts=len(x),
                    spearman=rho,
                    leave_one_min=min(keep_one_out),
                    leave_one_max=max(keep_one_out),
                )
            )
        # Equal weight on each prompt and each seed. The two terms reconstruct the pooled covariance.
        parts = {}
        for feature in ("raw", "capped", "coverage"):
            values = np.array([r[f"{feature}_{window}"] for r in observations]).reshape(
                -1, 2
            )
            between = np.mean(
                (values.mean(axis=1) - values.mean())
                * (subject.mean(axis=1) - subject.mean())
            )
            within = 0.25 * np.mean(
                (values[:, 1] - values[:, 0]) * (subject[:, 1] - subject[:, 0])
            )
            pooled = np.mean((values - values.mean()) * (subject - subject.mean()))
            if not np.isclose(between + within, pooled):
                raise ValueError(
                    "Within- and between-prompt covariance fail to reconstruct the total"
                )
            parts[feature] = np.array([pooled, between, within])
            components.append(
                dict(
                    cache_window=window,
                    feature=feature,
                    n_prompts=len(values),
                    total=pooled,
                    between=between,
                    within=within,
                )
            )
        if not np.allclose(parts["capped"] - parts["raw"], parts["coverage"]):
            raise ValueError(
                "The raw and capped covariances fail to reconstruct the gain covariance"
            )
    save("coverage-subject-ranks.csv", result)
    save("coverage-subject-covariance.csv", components)


def forecasts_for(observations, ids, seeds, protocol):
    subject = np.array([r["subject_tail"] for r in observations])
    second_group = seeds - ids == 34000
    intercepts = np.ones((len(ids), 1))
    if protocol == "leave_prompt_out":
        intercepts = np.column_stack((intercepts, second_group))
    coverage = [r["coverage_mid"] for r in observations]
    earlier_subject = [r["subject_mid"] for r in observations]
    designs = {
        "seed_mean": intercepts,
        "coverage": np.column_stack((intercepts, coverage)),
        "earlier_subject": np.column_stack((intercepts, earlier_subject)),
        "earlier_subject_and_coverage": np.column_stack(
            (intercepts, earlier_subject, coverage)
        ),
    }
    forecasts = {"zero": np.zeros(len(ids))}
    for name, design in designs.items():
        estimates = np.empty(len(ids))
        for pid in np.unique(ids):
            prompt = ids == pid
            if prompt.sum() != 2:
                raise ValueError(f"Missing paired seed for {pid}")
            groups = (None,) if protocol == "leave_prompt_out" else (False, True)
            for group in groups:
                train = ~prompt if group is None else ~prompt & (second_group != group)
                test = prompt if group is None else prompt & (second_group == group)
                weights, _, rank, _ = np.linalg.lstsq(
                    design[train], subject[train], rcond=None
                )
                if rank != design.shape[1]:
                    raise ValueError(f"Singular training fold for {pid}, {name}")
                estimates[test] = design[test] @ weights
        forecasts[name] = estimates
    return forecasts


def score_forecasts(observations, ids, seeds, protocol, forecasts):
    subject = np.array([r["subject_tail"] for r in observations])
    pairs, summary = [], []
    for name, estimates in forecasts.items():
        errors = estimates - subject
        base = forecasts["seed_mean"] - subject
        base_prior = forecasts["earlier_subject"] - subject
        for i, r in enumerate(observations):
            pairs.append(
                dict(
                    **r,
                    protocol=protocol,
                    predictor=name,
                    predicted=estimates[i],
                    error=errors[i],
                )
            )
        for scope, include in (
            ("both", np.ones(len(ids), dtype=bool)),
            ("seed1", seeds - ids == 24000),
            ("seed2", seeds - ids == 34000),
        ):
            mse_gain = [
                np.mean(
                    base[include & (ids == p)] ** 2 - errors[include & (ids == p)] ** 2
                )
                for p in np.unique(ids)
            ]
            prior_gain = [
                np.mean(
                    base_prior[include & (ids == p)] ** 2
                    - errors[include & (ids == p)] ** 2
                )
                for p in np.unique(ids)
            ]
            summary.append(
                dict(
                    protocol=protocol,
                    predictor=name,
                    sample=scope,
                    n=int(include.sum()),
                    rmse=np.sqrt(np.mean(errors[include] ** 2)),
                    mae=np.mean(np.abs(errors[include])),
                    bias=errors[include].mean(),
                    prompts_better_than_mean=sum(v > 0 for v in mse_gain),
                    prompts_better_than_prior=sum(v > 0 for v in prior_gain),
                )
            )
    return pairs, summary


if __name__ == "__main__":
    data = matched()
    association(data)
    prompt_ids = np.array([r["id"] for r in data])
    video_seeds = np.array([r["seed"] for r in data])
    scores, summaries = [], []
    for protocol in ("leave_prompt_out", "leave_prompt_and_seed_group_out"):
        forecasts = forecasts_for(data, prompt_ids, video_seeds, protocol)
        per_case, by_method = score_forecasts(
            data, prompt_ids, video_seeds, protocol, forecasts
        )
        scores.extend(per_case)
        summaries.extend(by_method)
    save("coverage-subject-predictions.csv", scores)
    save("coverage-subject-errors.csv", summaries)
