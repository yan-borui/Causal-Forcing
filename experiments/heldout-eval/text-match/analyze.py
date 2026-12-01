"""Rebuild paired text-retrieval scores and align them with the frozen visibility ratings."""

import argparse
from pathlib import Path

import numpy as np

from evaluate import ARMS, BASE, FRAMES, MODEL, RAW, REVISION, VARIANTS, read, validate
from panels import table, write_table


def frame_scores(scores, correct_index, candidates):
    own = scores[:, correct_index]
    competitors = scores.copy()
    competitors[:, correct_index] = -np.inf
    best = np.argmax(competitors, axis=1)
    rival = competitors[np.arange(len(FRAMES)), best]
    for i, frame in enumerate(FRAMES):
        yield dict(
            frame=frame,
            correct_cosine=own[i],
            best_other_id=candidates[best[i]],
            best_other_cosine=rival[i],
            margin_x100=100 * (own[i] - rival[i]),
            rank=1 + np.count_nonzero(scores[i] > own[i]),
            top1=int(own[i] > rival[i]),
            tied_at_top=int(own[i] == rival[i]),
        )


def score_videos(raw, ratings_file):
    prompts = read(BASE / "prompts_heldout.json")
    ids = [p["id"] for p in prompts]
    manifest = read(raw / "manifest.json")
    if (
        len(set(ids)) != 20
        or (manifest["model"], manifest["revision"], manifest["frames"])
        != (MODEL, REVISION, list(FRAMES))
        or [(s["id"], s["prompt"]) for s in manifest["prompts"]]
        != [(p["id"], p["prompt"]) for p in prompts]
    ):
        raise ValueError(
            "Raw measurements differ from the 20 frozen texts, model or frame schedule"
        )
    ratings = {}
    if ratings_file is not None:
        rating_rows = table(ratings_file)
        ratings = {
            (int(r["id"]), int(r["seed"]), r["method"], int(r["frame"])): r["rating"]
            for r in rating_rows
        }
        if (
            len(ratings) != len(rating_rows)
            or len(ratings) != len(prompts) * len(ARMS) * len(FRAMES)
            or set(ratings.values()) - {"V", "A", "U"}
        ):
            raise ValueError(
                "Expected one visibility judgement at each original observation"
            )
    frames, videos = [], []
    for idx, p in enumerate(prompts):
        for method in ARMS:
            record = read(raw / f"{p['id']}-{method}.json")
            validate(record, p, method, ids)
            for variant in VARIANTS:
                identity = dict(
                    id=p["id"], seed=p["seed"], method=method, variant=variant
                )
                samples = list(
                    frame_scores(np.asarray(record["cosines"][variant]), idx, ids)
                )
                for r in samples:
                    rating = (
                        ratings[p["id"], p["seed"], method, r["frame"]]
                        if ratings
                        else ""
                    )
                    frames.append(dict(**identity, **r, rating=rating))
                first, late = samples[0], samples[1:]
                margin = np.mean([r["margin_x100"] for r in late])
                hits = sum(r["top1"] for r in late)
                videos.append(
                    dict(
                        **identity,
                        first_margin=first["margin_x100"],
                        late_margin=margin,
                        margin_change=margin - first["margin_x100"],
                        late_cosine=np.mean([r["correct_cosine"] for r in late]),
                        first_hit=first["top1"],
                        late_hits=hits,
                        late_top1_pct=100 * hits / len(late),
                    )
                )
    return frames, videos


def compare(videos):
    means, paired = [], []
    for variant in VARIANTS:
        by_arm = {}
        for method in ARMS:
            group = [
                r for r in videos if r["variant"] == variant and r["method"] == method
            ]
            by_arm[method] = group
            values = {
                k: np.mean([r[k] for r in group])
                for k in ("first_margin", "late_margin", "margin_change", "late_cosine")
            }
            means.append(
                dict(
                    variant=variant,
                    method=method,
                    n=len(group),
                    first_hits=sum(r["first_hit"] for r in group),
                    late_hits=sum(r["late_hits"] for r in group),
                    late_frames=len(group) * (len(FRAMES) - 1),
                    **values,
                )
            )
        draws = np.random.default_rng(20261201).integers(
            0, len(by_arm["capped"]), size=(20000, len(by_arm["capped"]))
        )
        for reference in ("attention", "causal_sliding"):
            cap, ref = by_arm["capped"], by_arm[reference]
            if [(r["id"], r["seed"]) for r in cap] != [
                (r["id"], r["seed"]) for r in ref
            ]:
                raise ValueError("Cannot pair different video identities")
            for metric in (
                "late_margin",
                "margin_change",
                "late_cosine",
                "late_top1_pct",
            ):
                diff = np.asarray([a[metric] - b[metric] for a, b in zip(cap, ref)])
                low, high = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
                paired.append(
                    dict(
                        variant=variant,
                        method="capped",
                        reference=reference,
                        metric=metric,
                        n=len(diff),
                        delta=diff.mean(),
                        ci_low=low,
                        ci_high=high,
                        positive=np.count_nonzero(diff > 0),
                        negative=np.count_nonzero(diff < 0),
                        tied=np.count_nonzero(diff == 0),
                    )
                )
    return means, paired


def visibility(frames):
    late = [r for r in frames if r["frame"] != 0 and r["variant"] == "full"]
    result = []
    for arm in ("all", *ARMS):
        for rating in ("V", "A", "U"):
            group = [
                r
                for r in late
                if r["rating"] == rating and (arm == "all" or r["method"] == arm)
            ]
            result.append(
                dict(
                    method=arm,
                    rating=rating,
                    n_frames=len(group),
                    n_prompts=len({r["id"] for r in group}),
                    top1=sum(r["top1"] for r in group),
                    margin_x100=np.mean([r["margin_x100"] for r in group])
                    if group
                    else "",
                )
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination for tables; defaults to the parent of the raw directory",
    )
    parser.add_argument(
        "--ratings", type=Path, help="Visibility ratings for exactly these videos"
    )
    args = parser.parse_args()
    ratings_file = args.ratings
    if ratings_file is None and args.raw.resolve() == RAW.resolve():
        ratings_file = BASE / "visibility/frames.csv"
    output = args.output or args.raw.parent
    frames, videos = score_videos(args.raw, ratings_file)
    means, paired = compare(videos)
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "frame-scores": frames,
        "by-video": videos,
        "by-method": means,
        "paired": paired,
    }
    if ratings_file is not None:
        tables["by-visibility"] = visibility(frames)
    elif (output / "by-visibility.csv").exists():
        raise ValueError(
            "Choose a new output directory for the run without visibility ratings"
        )
    for name, rows in tables.items():
        write_table(output / f"{name}.csv", rows)
    print(
        f"Rebuilt three input comparisons on {len(frames) // len(VARIANTS)} scored frames."
    )
