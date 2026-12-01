"""Join the fixed observations with method/seed identity and archived segment scores."""

import csv
import itertools
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prefix_drift import METHODS, PROJECT


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        fields = csv.DictWriter(stream, fieldnames=list(rows[0]))
        fields.writeheader()
        fields.writerows(rows)


def joined():
    ratings = read(HERE / "ratings.csv")
    key = read(HERE / "key.csv")
    identity = {(int(r["id"]), r["code"]): (int(r["seed"]), r["method"]) for r in key}
    scores = {
        (int(r["id"]), int(r["seed"]), r["method"]): r
        for r in read(PROJECT / "sliding-baseline/output/paired-segments.csv")
        if r["start"] == "20"
    }
    expected = set(identity)
    seen = set()
    rows = []
    for r in ratings:
        pid, code = int(r["id"]), r["code"]
        item = pid, code
        if item not in expected or item in seen:
            raise ValueError(f"Wrong or duplicate panel {item}")
        seen.add(item)
        visible = int(r["visible"])
        action, target = r["action"], r["target"]
        if (
            visible not in range(8)
            or not r["observation"].strip()
            or action not in "YNU"
            or target not in "YNU"
            or len(action) != 1
            or len(target) != 1
            or (target == "Y" and action != "Y")
            or (action == "Y" and visible < 2)
        ):
            raise ValueError(f"Invalid observation {item}")
        seed, method = identity[item]
        score = scores[pid, seed, method]
        rows.append(
            dict(
                id=pid,
                code=code,
                seed=seed,
                method=method,
                visible=visible,
                action=action,
                target=target,
                observation=r["observation"],
                **{
                    k: float(score[k]) for k in ("subject_pct", "musiq", "flow_top5_px")
                },
            )
        )
    scored = {(r["id"], r["seed"], r["method"]) for r in rows}
    seeds_by_prompt = defaultdict(set)
    for pid, seed, _ in scored:
        seeds_by_prompt[pid].add(seed)
    if (
        len(key) != 120
        or len(scores) != 120
        or seen != expected
        or scored != set(scores)
        or len(seeds_by_prompt) != 12
        or any(len(seeds) != 2 for seeds in seeds_by_prompt.values())
    ):
        raise ValueError("Incomplete panel/score coverage")
    return rows


def method_counts(rows):
    counts = []
    for method in METHODS:
        clips = [r for r in rows if r["method"] == method]
        if len(clips) != 24:
            raise ValueError(f"Unmatched method {method}")
        summary = dict(
            method=method,
            videos=len(clips),
            fully_visible=sum(r["visible"] == 7 for r in clips),
            glimpsed=sum(0 < r["visible"] < 7 for r in clips),
            never_visible=sum(r["visible"] == 0 for r in clips),
            visible_frames=sum(r["visible"] for r in clips),
            frames=len(clips) * 7,
        )
        for kind in ("action", "target"):
            labels = Counter(r[kind] for r in clips)
            summary.update({f"{kind}_{label}": labels[label] for label in "YNU"})
        counts.append(summary)
    return counts


def comparisons(rows):
    by_seed = defaultdict(dict)
    for r in rows:
        by_seed[r["id"], r["seed"]][r["method"]] = r
    if any(set(v) != set(METHODS) for v in by_seed.values()):
        raise ValueError("Missing a matched method within seed")
    contrasts = []
    for ref in ("causal_sliding", "attention", "mixture"):
        for kind in ("fully_visible", "action", "target"):
            wins = Counter()
            for arms in by_seed.values():
                pair = [arms[x] for x in ("capped", ref)]
                yes = tuple(
                    int(
                        r["visible"] == 7 if kind == "fully_visible" else r[kind] == "Y"
                    )
                    for r in pair
                )
                wins[yes] += 1
            contrasts.append(
                dict(
                    method="capped",
                    reference=ref,
                    criterion=kind,
                    both=wins[1, 1],
                    capped_only=wins[1, 0],
                    reference_only=wins[0, 1],
                    neither_confirmed=wins[0, 0],
                )
            )
    return contrasts


def label_transitions(rows):
    lookup = {(r["id"], r["seed"], r["method"]): r for r in rows}
    groups = sorted({(r["id"], r["seed"]) for r in rows})
    records = []
    for ref in ("causal_sliding", "attention", "mixture"):
        for criterion in ("action", "target"):
            cross = Counter(
                (
                    lookup[pid, seed, "capped"][criterion],
                    lookup[pid, seed, ref][criterion],
                )
                for pid, seed in groups
            )
            for a, b in itertools.product("YNU", repeat=2):
                records.append(
                    dict(
                        reference=ref,
                        criterion=criterion,
                        capped_label=a,
                        reference_label=b,
                        count=cross[a, b],
                    )
                )
    return records


def uncertainty_bounds(transitions):
    groups = defaultdict(list)
    for row in transitions:
        groups[row["reference"], row["criterion"]].append(row)
    records = []
    for (reference, criterion), rows in groups.items():
        # Each U can represent either outcome. Sum the smallest and largest
        # compatible paired differences without treating unknowns as failures.
        lower = sum(
            r["count"] * ((r["capped_label"] == "Y") - (r["reference_label"] != "N"))
            for r in rows
        )
        upper = sum(
            r["count"] * ((r["capped_label"] != "N") - (r["reference_label"] == "Y"))
            for r in rows
        )
        observed = sum(
            r["count"] * ((r["capped_label"] == "Y") - (r["reference_label"] == "Y"))
            for r in rows
        )
        n = sum(r["count"] for r in rows)
        records.append(
            dict(
                reference=reference,
                criterion=criterion,
                pairs=n,
                confirmed_difference=observed,
                min_difference=lower,
                max_difference=upper,
                min_pp=100 * lower / n,
                max_pp=100 * upper / n,
            )
        )
    return records


def metric_agreement(rows):
    strata = defaultdict(list)
    for r in rows:
        strata[r["id"], r["seed"]].append(r)
    out = []
    for kind in ("action", "target"):
        for metric in ("subject_pct", "musiq", "flow_top5_px"):
            prompt_scores = defaultdict(list)
            total = 0
            for (pid, _), clips in strata.items():
                agreements = []
                for a, b in itertools.combinations(clips, 2):
                    if {a[kind], b[kind]} != {"Y", "N"}:
                        continue
                    yes, no = (a, b) if a[kind] == "Y" else (b, a)
                    agreements.append(
                        1
                        if yes[metric] > no[metric]
                        else 0
                        if yes[metric] < no[metric]
                        else 0.5
                    )
                if agreements:
                    prompt_scores[pid].append(mean(agreements))
                    total += len(agreements)
            average = (
                mean(mean(values) for values in prompt_scores.values())
                if prompt_scores
                else ""
            )
            out.append(
                dict(
                    criterion=kind,
                    metric=metric,
                    n_prompts=len(prompt_scores),
                    n_seeds=sum(map(len, prompt_scores.values())),
                    n_pairs=total,
                    agreement=average,
                )
            )
    return out


if __name__ == "__main__":
    observations = joined()
    write("decoded-ratings.csv", observations)
    write("method-counts.csv", method_counts(observations))
    write("paired-confirmations.csv", comparisons(observations))
    transitions = label_transitions(observations)
    write("label-transitions.csv", transitions)
    write("uncertainty-bounds.csv", uncertainty_bounds(transitions))
    write("metric-agreement.csv", metric_agreement(observations))
