"""Join the frozen anonymous ratings to DINO and compare methods within prompts."""

import numpy as np

from panels import FRAMES, HERE, TARGETS, table, write_table
from summarize import ARMS, BASE, COMPARISONS, OUT, read
from coverage_prediction import ranks


TAIL_FRAMES = FRAMES[1:]
N_TIMES = len(TAIL_FRAMES)


def decode():
    prompts = {p["source_line"]: p for p in read(BASE / "prompts_heldout.json")}
    targets = {int(r["source_line"]): r for r in table(TARGETS)}
    key = table(HERE / "key.csv")
    ratings = table(HERE / "ratings.csv")
    by_code = {(int(r["source_line"]), r["code"]): r for r in ratings}
    expected = {(line, letter) for line in prompts for letter in "ABCD"}
    if (
        set(prompts) != set(targets)
        or set(by_code) != expected
        or len(ratings) != len(expected)
    ):
        raise ValueError(
            "The anonymous ratings must cover all four rows of every prompt"
        )
    if (
        len(key) != len(expected)
        or {(int(r["source_line"]), r["code"]) for r in key} != expected
    ):
        raise ValueError("The method key and the frozen ratings differ")
    if {(int(r["source_line"]), r["method"]) for r in key} != {
        (i, m) for i in prompts for m in ARMS
    }:
        raise ValueError("Expected one video per method and prompt")
    decoded, frames = [], []
    for row in key:
        line, code, method = int(row["source_line"]), row["code"], row["method"]
        prompt, rating, target = prompts[line], by_code[line, code], targets[line]
        pid, seed = int(row["id"]), int(row["seed"])
        score = read(OUT / f"scores/subject/{pid:03d}-{method}.json")
        if (score["id"], score["seed"], score["method"]) != (pid, seed, method) or (
            pid,
            seed,
        ) != (prompt["id"], prompt["seed"]):
            raise ValueError(f"Unmatched DINO score at M{line:03d} {code}")
        first, tail = rating["first"], rating["tail"]
        if len(first) != 1 or len(tail) != N_TIMES or set(first + tail) - set("VAU"):
            raise ValueError(f"Incomplete ratings at M{line:03d} {code}")
        anchor = np.asarray(score["global_anchor"], dtype=float)
        if (
            anchor.shape != (480,)
            or len(score["segments"]) != 3
            or not np.isfinite(anchor).all()
        ):
            raise ValueError(f"Incomplete DINO measurements at M{line:03d} {code}")
        info = dict(
            source_line=line,
            id=pid,
            seed=seed,
            code=code,
            method=method,
            target=target["target"],
            previously_shown=int(target["previously_shown"]),
        )
        decoded.append(
            dict(
                **info,
                first=first,
                tail=tail,
                visible=tail.count("V"),
                absent=tail.count("A"),
                uncertain=tail.count("U"),
                segment_dino=100 * score["segments"][2]["subject"],
                sampled_anchor=100 * anchor[list(TAIL_FRAMES)].mean(),
                observation=rating["observation"],
            )
        )
        for frame, label in zip(FRAMES, first + tail):
            frames.append(
                dict(
                    **info,
                    frame=frame,
                    seconds=frame / 16,
                    rating=label,
                    global_anchor=100 * anchor[frame],
                )
            )
    write_table(HERE / "decoded.csv", decoded)
    write_table(HERE / "frames.csv", frames)
    return decoded


def by_method(rows):
    summary = []
    for method in ARMS:
        group = [r for r in rows if r["method"] == method]
        counts = {
            name: sum(r[name] for r in group)
            for name in ("visible", "absent", "uncertain")
        }
        summary.append(
            dict(
                method=method,
                videos=len(group),
                observations=len(group) * N_TIMES,
                first_V=sum(r["first"] == "V" for r in group),
                first_A=sum(r["first"] == "A" for r in group),
                first_U=sum(r["first"] == "U" for r in group),
                **counts,
                confirmed_pct=100 * counts["visible"] / (len(group) * N_TIMES),
                all_V=sum(r["visible"] == N_TIMES for r in group),
                any_V=sum(r["visible"] > 0 for r in group),
                all_A=sum(r["absent"] == N_TIMES for r in group),
            )
        )
    write_table(HERE / "by-method.csv", summary)


def compare(rows):
    by_arm = {m: {r["source_line"]: r for r in rows if r["method"] == m} for m in ARMS}
    pairs, summaries, agreement = [], [], []
    for method, reference in COMPARISONS:
        contrast = dict(method=method, reference=reference)
        group = []
        for line, candidate in sorted(by_arm[method].items()):
            base = by_arm[reference][line]
            count = candidate["visible"] - base["visible"]
            group.append(
                dict(
                    **contrast,
                    source_line=line,
                    seed=candidate["seed"],
                    first_both_V=int(candidate["first"] == base["first"] == "V"),
                    previously_shown=candidate["previously_shown"],
                    visible_delta=count,
                    lower_count=count - base["uncertain"],
                    upper_count=count + candidate["uncertain"],
                    segment_dino_delta=candidate["segment_dino"] - base["segment_dino"],
                    sampled_anchor_delta=candidate["sampled_anchor"]
                    - base["sampled_anchor"],
                )
            )
        pairs.extend(group)
        for scope, subset in (
            ("all", group),
            ("first_both_visible", [r for r in group if r["first_both_V"]]),
            ("previously_unshown", [r for r in group if not r["previously_shown"]]),
        ):
            n = len(subset)
            d = np.array([r["visible_delta"] for r in subset])
            draws = np.random.default_rng(20261201).integers(0, n, (20000, n))
            point = 100 / N_TIMES
            low, high = np.quantile(d[draws].mean(axis=1) * point, [0.025, 0.975])
            summaries.append(
                dict(
                    **contrast,
                    scope=scope,
                    n=n,
                    delta_pp=d.mean() * point,
                    ci_low=low,
                    ci_high=high,
                    uncertain_low=np.mean([r["lower_count"] for r in subset]) * point,
                    uncertain_high=np.mean([r["upper_count"] for r in subset]) * point,
                    positive=int((d > 0).sum()),
                    ties=int((d == 0).sum()),
                    negative=int((d < 0).sum()),
                )
            )
            for metric in ("segment_dino", "sampled_anchor"):
                values = np.array([r[metric + "_delta"] for r in subset])
                sign = np.sign(d) * np.sign(values)
                rho = (
                    np.corrcoef(ranks(d), ranks(values))[0, 1]
                    if np.ptp(d) and np.ptp(values)
                    else ""
                )
                agreement.append(
                    dict(
                        **contrast,
                        scope=scope,
                        n=n,
                        metric=metric,
                        spearman=rho,
                        same=int((sign > 0).sum()),
                        opposite=int((sign < 0).sum()),
                        visibility_only_tie=int(((d == 0) & (values != 0)).sum()),
                        metric_only_tie=int(((values == 0) & (d != 0)).sum()),
                        both_tie=int(((values == 0) & (d == 0)).sum()),
                    )
                )
    write_table(HERE / "per-prompt.csv", pairs)
    write_table(HERE / "paired.csv", summaries)
    write_table(HERE / "metric-agreement.csv", agreement)


if __name__ == "__main__":
    ratings = decode()
    by_method(ratings)
    compare(ratings)
    print(
        f"Paired {len(ratings)} videos with {len(ratings) * N_TIMES} tail observations and their original DINO scores."
    )
