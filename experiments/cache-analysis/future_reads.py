"""Follow the same surviving history through two clean cache reads, without re-generation."""

import csv
import gzip
import json
import numpy as np

from quota_effects import BUDGET, PROJECT, save


def records(file):
    with gzip.open(file, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def distance(a, b):
    return np.abs(a - b).sum() / 2


def calibrate_age_profile(rows, profiles, column):
    """Rescale an available forecast by mean age-specific target vs forecast mass.

    The age-density lookup comes from the other prompts' next reads. The two
    staircase seeds are held out together and weighted as one training prompt.
    """
    for row in rows:
        layer, q = row["layer"], row["query"]
        by_prompt = {}
        for seed in (34001, 24017, 34017, 34079):
            label = seed % 10000
            if label == row["seed"] % 10000:
                continue
            bins, prior, target = profiles[seed, layer, q]
            by_prompt.setdefault(label, []).append(
                [
                    np.bincount(bins, weights=prior, minlength=5),
                    np.bincount(bins, weights=target, minlength=5),
                ]
            )
        supply, demand = np.mean(
            [np.mean(seeds, axis=0) for seeds in by_prompt.values()], axis=0
        )
        density = np.divide(demand, supply, out=np.ones_like(supply), where=supply > 0)
        bins, prior, target = profiles[row["seed"], layer, q]
        forecast = prior * density[bins]
        forecast /= forecast.sum()
        row[column] = distance(forecast, target)


def prior_read(event, prior_mass, prior_length, kept_sources):
    """Quantities available from the preceding clean read and a proposed selection.

    No score from the compression block is used. The previous read saw every
    old candidate plus the ten sink frames and one still-protected recent frame.
    """
    frame, available, selected, _ = np.asarray(event["frames"], dtype=int).T
    q = event["query"]
    if (
        len(prior_mass) != q
        or not np.isclose(prior_mass.sum(), 1, atol=5e-5)
        or frame.min() < 10
        or frame.max() >= q - 1
        or np.any(available <= 0)
        or np.any(selected > available)
        or available.sum() != prior_length - 11 * 1560
        or not np.array_equal(frame[selected > 0], kept_sources)
        or not np.isclose(
            prior_mass[frame].sum(), prior_mass[10 : q - 1].sum(), atol=1e-6
        )
    ):
        raise ValueError(
            "Candidate source counts do not match the preceding attention window"
        )
    mass = prior_mass[frame]
    mass = mass / mass.sum()
    has_survivors = selected > 0
    mass_by_supply = mass * selected / available
    # With frame counts fixed and tokens drawn uniformly within each frame,
    # mass_by_supply is the expected retained mass *before* renormalizing.
    summaries = dict(
        prior_retained_floor=mass[selected == available].sum(),
        prior_retained_ceiling=mass[has_survivors].sum(),
        prior_retained_exchangeable=mass_by_supply.sum(),
        physical_fraction_retained=selected.sum() / available.sum(),
    )
    distributions = {}
    for name, values in (
        ("prior_source_mass", mass),
        ("prior_density", mass_by_supply),
    ):
        remaining = values[has_survivors]
        distributions[name] = remaining / remaining.sum()
    return distributions, summaries


def main():
    rows = []
    clips = []
    profiles = {
        column: {}
        for column in (
            "tv_age_slots",
            "tv_age_slots_now",
            "tv_age_prior_density_next",
            "tv_age_prior_density_now",
        )
    }
    for seed in (34001, 24017, 34017, 34079):
        folder = PROJECT / "attention-audit/output" / str(seed)
        meta = json.loads((folder / "case.json").read_text(encoding="utf-8"))
        if meta["seed"] != seed:
            raise ValueError(f"Wrong audit case {seed}")
        masses = {
            (r["layer"], r["chunk"]): np.array(r["mass"])
            for r in records(folder / "source-attention.jsonl.gz")
        }
        with (folder / "attention.csv").open(encoding="utf-8") as stream:
            lengths = {
                (int(r["layer"]), int(r["chunk"])): int(r["keys"])
                for r in csv.DictReader(stream)
            }
        trace = folder / "traces" / f"{meta['id']:03d}-attention.jsonl.gz"
        for r in records(trace):
            layer, q = r["layer"], r["query"]
            counts = {f: actual for f, _, actual, _ in r["frames"] if actual}
            sources = np.array(sorted(counts))
            slots = np.array([counts[f] for f in sources])
            # The q-1 through q+2 latent frames form the four protected recent frames.
            # Read the original sources of eligible old tokens, not their rotated time IDs.
            if sources.min() < 10 or sources.max() >= q - 1 or slots.sum() != BUDGET:
                raise ValueError("Old, sink and recent pools are not disjoint")
            now, later = masses[layer, q], masses[layer, q + 3]
            len_now, len_next = lengths[layer, q], lengths[layer, q + 3]
            if (len_now, len_next) != (24960, 29640):
                raise ValueError(f"Unmatched read phases: {seed=} {q=} {layer=}")
            for mass in (now, later):
                if (
                    not np.isclose(mass.sum(), 1, atol=5e-5)
                    or np.any(mass < 0)
                    or mass[sources].sum() <= 0
                    or not np.isclose(
                        mass[10 : q - 1].sum(), mass[sources].sum(), atol=1e-6
                    )
                ):
                    raise ValueError(
                        "Frame marginals do not identify the surviving history"
                    )
            p_now = now[sources] / now[sources].sum()
            p_later = later[sources] / later[sources].sum()
            occupancy = slots / BUDGET
            predictions, retention = prior_read(
                r, masses[layer, q - 3], lengths[layer, q - 3], sources
            )
            pre_scores = {}
            for name, forecast in predictions.items():
                pre_scores[f"tv_{name}_now"] = distance(forecast, p_now)
                pre_scores[f"tv_{name}_next"] = distance(forecast, p_later)
            # Distance behind the most recent eligible latent frame, measured in
            # blocks of three and binned as 0, 1, 2–3, 4–7, 8 or more blocks.
            age_bins = np.digitize((q - 2 - sources) // 3, [1, 2, 4, 8])
            prior_density = predictions["prior_density"]
            for column, prior, target in (
                ("tv_age_slots", occupancy, p_later),
                ("tv_age_slots_now", occupancy, p_now),
                ("tv_age_prior_density_next", prior_density, p_later),
                ("tv_age_prior_density_now", prior_density, p_now),
            ):
                profiles[column][seed, layer, q] = (age_bins, prior, target)
            uniform = np.full(len(sources), 1 / len(sources))
            rows.append(
                dict(
                    seed=seed,
                    label=meta["label"],
                    layer=layer,
                    query=q,
                    start=10 * (max(0, 4 * q - 3) // 160),
                    old_share_now=BUDGET / len_now,
                    old_share_next=BUDGET / len_next,
                    old_mass_now=now[sources].sum(),
                    old_mass_next=later[sources].sum(),
                    tv_previous=distance(p_now, p_later),
                    tv_slots=distance(occupancy, p_later),
                    tv_uniform=distance(uniform, p_later),
                    tv_slots_now=distance(occupancy, p_now),
                    **pre_scores,
                    **retention,
                )
            )
    for column, profile in profiles.items():
        calibrate_age_profile(rows, profile, column)
    for seed in (34001, 24017, 34017, 34079):
        case = [r for r in rows if r["seed"] == seed]
        if len(case) != 510 or len({(r["layer"], r["query"]) for r in case}) != 510:
            raise ValueError("Incomplete compression coverage")
        for window in (0, 10, 20):
            group = [r for r in case if r["start"] == window]
            keys = (
                "old_mass_now",
                "old_mass_next",
                "tv_previous",
                "tv_slots",
                "tv_uniform",
                "tv_age_slots",
                "tv_slots_now",
                "tv_age_slots_now",
                "tv_prior_source_mass_now",
                "tv_prior_source_mass_next",
                "tv_prior_density_now",
                "tv_prior_density_next",
                "prior_retained_floor",
                "prior_retained_ceiling",
                "prior_retained_exchangeable",
                "physical_fraction_retained",
                "tv_age_prior_density_next",
                "tv_age_prior_density_now",
            )
            means = {k: np.mean([r[k] for r in group]) for k in keys}
            clips.append(
                dict(
                    seed=seed,
                    label=case[0]["label"],
                    start=window,
                    n=len(group),
                    previous_closer=sum(
                        r["tv_previous"] < r["tv_slots"] for r in group
                    ),
                    **means,
                )
            )
    save("next-read-events.csv", rows)
    save("next-read-by-video.csv", clips)


if __name__ == "__main__":
    main()
