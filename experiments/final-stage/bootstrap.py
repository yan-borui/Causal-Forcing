"""CPU-only reconstruction from the compact per-video tables, using NumPy only."""

import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "summary"
TIMES = (0, 10, 20)
MAIN = ("dino", "musiq", "raft")
CLIP = ("clip_margin", "clip_hits")
EXTRA = (
    "rgb_span",
    "extreme_pct",
    "channel_bias_pct",
    "median_mad",
    "exact",
    "dit_mib",
)
PROBE = (
    "rho01",
    "rho01_raw",
    "rho0",
    "rho1",
    "rho2",
    "rho3",
    "rho4",
    "cos_0_3",
    "adjacent_l2",
    "sink",
    "history",
    "recent",
)
DRAWS = np.random.default_rng(20261130).integers(0, 20, (20000, 20))
A = "attention"
B = "D2+C1_120"
M = "D2+C1_112"


def table(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(out, name, rows):
    dest = out / name
    tmp = dest.with_suffix(".part")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)


def interval(x):
    x = np.asarray(x, dtype=float)
    assert x.shape == (20,) and np.isfinite(x).all()
    lo, hi = np.quantile(x[DRAWS].mean(1), [0.025, 0.975])
    return dict(
        delta=float(x.mean()),
        low=float(lo),
        high=float(hi),
        positive=int((x > 0).sum()),
        negative=int((x < 0).sum()),
        ties=int((x == 0).sum()),
    )


def frame(rows):
    ids = sorted({int(r["id"]) for r in rows})
    assert len(ids) == 20
    lookup = {}
    for r in rows:
        rep, pid = int(r["rep"]), int(r["id"])
        key = rep, r["arm"], int(r["start"]), pid
        assert key not in lookup and int(r["seed"]) == 48000 + pid - 1000 + 10000 * (
            rep - 1
        )
        lookup[key] = r

    def values(rep, arm, t, metric):
        return np.asarray([float(lookup[rep, arm, t, i][metric]) for i in ids])

    return ids, values


def decide(rows, motion, checks, policy):
    ids, v = frame(rows)
    options = {}
    for arm in (B, M):

        def late(metric):
            return v(1, arm, 20, metric)

        def change(metric):
            return late(metric) - v(1, A, 20, metric)

        matched = [
            r
            for r in motion
            if int(r["rep"]) == 1
            and r["arm"] == arm
            and not int(r["strict"])
            and int(r["matched"])
        ]
        assert sorted(int(r["id"]) for r in matched) == ids, (
            "Inspect missing matched motion"
        )
        ratio = np.mean([float(r["local"]) for r in matched]) / np.mean(
            [float(r["local_ref"]) for r in matched]
        )
        flows = late("raft")
        active = int((flows >= policy["min_flow"]).sum())
        exact = int(late("exact").sum())
        hg1 = (
            exact == policy["max_exact"]
            and active >= policy["min_videos"]
            and flows.mean() >= policy["min_mean_flow"]
            and ratio >= policy["min_motion_fraction"]
        )
        colors = {k: interval(change(k)) for k in policy["color_indicators"]}
        hits = int(late("clip_hits").sum())
        hg2 = hits >= policy["min_hits"] and all(x["low"] <= 0 for x in colors.values())
        audit = [r for r in checks if int(r["rep"]) == 1 and r["arm"] == arm]
        assert sorted(int(r["id"]) for r in audit) == ids
        exact_prefix = sum(str(r["prefix_equal"]) == "True" for r in audit)
        peak = float(late("dit_mib").max())
        hg3 = exact_prefix == policy["prefix_count"] and peak <= policy["max_dit_mib"]
        d, q, c = (float(change(k).mean()) for k in ("dino", "musiq", "clip_margin"))
        options[arm] = dict(
            hg1=bool(hg1),
            hg2=bool(hg2),
            hg3=bool(hg3),
            exact=exact,
            exact_all=int(late("exact_all").sum()),
            active=active,
            flow=float(flows.mean()),
            local_fraction=float(ratio),
            matched_pairs=sum(int(r["matched"]) for r in matched),
            hits=hits,
            color=colors,
            prefix=exact_prefix,
            peak_mib=peak,
            delta_dino=d,
            delta_musiq=q,
            delta_clip_margin=c,
            score=d / 0.5 + q / 1.5 + 0.5 * c,
        )
    for arm, q, d in policy["priority"]:
        r = options[arm]
        if (
            r["hg1"]
            and r["hg2"]
            and r["hg3"]
            and r["delta_musiq"] >= q
            and r["delta_dino"] >= d
        ):
            primary, branch = arm, "IF" if arm == B else "ELIF"
            break
    else:
        pool = [arm for arm in (B, M) if options[arm]["hg3"]]
        if not pool:
            raise ValueError("No arm passed HG3")
        primary, branch = max(pool, key=lambda arm: options[arm]["score"]), "ELSE"
    return dict(primary=primary, branch=branch, policy=policy, options=options)


def summarize(out, rows, motion, probes, primary):
    ids, v = frame(rows)
    arms = {
        rep: sorted({r["arm"] for r in rows if int(r["rep"]) == rep}) for rep in (1, 2)
    }
    assert set(arms[2]) == {A, primary}
    statistics, interaction, paired, curve, means = [], [], [], [], []

    def contrast(rep, arm, ref, t, metric, x, y, kind="score"):
        # Rows are always prompt clusters. For the combined estimate, the
        # two matched seeds stay together before resampling the 20 IDs.
        statistics.append(
            dict(
                kind=kind,
                rep=rep,
                arm=arm,
                reference=ref,
                start=t,
                metric=metric,
                prompts=20,
                pairs=40 if rep == "both" else 20,
                value=float(x.mean()),
                baseline=float(y.mean()),
                **interval(x - y),
            )
        )

    for rep, methods in arms.items():
        for arm in methods:
            track_rows = [
                r
                for r in motion
                if int(r["rep"]) == rep
                and r["arm"] == arm
                and not int(r["strict"])
                and int(r["matched"])
            ]
            local = np.mean([float(r["local"]) for r in track_rows])
            ref_local = np.mean([float(r["local_ref"]) for r in track_rows])
            for t in TIMES:
                means.append(
                    dict(
                        rep=rep,
                        arm=arm,
                        start=t,
                        n=len(ids),
                        **{k: v(rep, arm, t, k).mean() for k in MAIN},
                        active=int((v(rep, arm, t, "raft") >= 6.0).sum()),
                        clip_margin=v(rep, arm, t, "clip_margin").mean()
                        if t == 20
                        else "",
                        hits=int(v(rep, arm, t, "clip_hits").sum()) if t == 20 else "",
                        exact=int(v(rep, arm, t, "exact").sum()),
                        extreme_pct=v(rep, arm, t, "extreme_pct").mean(),
                        channel_bias_pct=v(rep, arm, t, "channel_bias_pct").mean(),
                        peak_mib=v(rep, arm, t, "dit_mib").max(),
                        matched_pairs=sum(int(r["matched"]) for r in track_rows)
                        if t == 20
                        else "",
                        local=local if t == 20 else "",
                        local_ref=ref_local if t == 20 else "",
                        local_fraction=local / ref_local if t == 20 else "",
                    )
                )
            refs = [A]
            if rep == 1 and arm in (B, M):
                refs.extend(
                    [
                        "causal_sliding",
                        "capped",
                        "mixture",
                        "causal_official_long",
                        "D2",
                    ]
                )
            if arm == B and rep == 1:
                refs.extend([M, "C1_120"])
            if arm == "D2" and "D1" in methods:
                refs.append("D1")
            for ref in refs:
                if arm == ref:
                    continue
                for t in TIMES:
                    fields = MAIN + (CLIP + EXTRA if t == 20 else ())
                    for k in fields:
                        contrast(
                            rep, arm, ref, t, k, v(rep, arm, t, k), v(rep, ref, t, k)
                        )
            if arm != A:
                for j, pid in enumerate(ids):
                    values = {
                        f"{k}_{t}": v(rep, arm, t, k)[j] - v(rep, A, t, k)[j]
                        for t in TIMES
                        for k in MAIN
                    }
                    values.update(
                        {k: v(rep, arm, 20, k)[j] - v(rep, A, 20, k)[j] for k in CLIP}
                    )
                    paired.append(
                        dict(
                            rep=rep,
                            id=pid,
                            seed=47000 + pid + 10000 * (rep - 1),
                            arm=arm,
                            **values,
                        )
                    )
    for t in TIMES:
        for k in MAIN + (CLIP + EXTRA if t == 20 else ()):
            both = [
                np.mean([v(r, arm, t, k) for r in (1, 2)], axis=0)
                for arm in (primary, A)
            ]
            contrast("both", primary, A, t, k, *both)
            if k in EXTRA:
                continue
            x = v(1, B, t, k) - v(1, "D2", t, k)
            y = v(1, "C1_120", t, k) - v(1, A, t, k)
            contrast(
                1,
                "D2+C1_120 minus D2",
                "C1_120 minus attention",
                t,
                k,
                x,
                y,
                "interaction",
            )
            for pid, xx, yy in zip(ids, x, y):
                interaction.append(
                    dict(
                        id=pid,
                        seed=47000 + pid,
                        start=t,
                        metric=k,
                        on_d2=xx,
                        on_attention=yy,
                        interaction=xx - yy,
                    )
                )
    paired_motion = {}
    for rep, methods in arms.items():
        for arm in methods:
            if arm == A:
                continue
            records = sorted(
                (
                    r
                    for r in motion
                    if int(r["rep"]) == rep and r["arm"] == arm and not int(r["strict"])
                ),
                key=lambda r: int(r["id"]),
            )
            assert len(records) == 20
            if all(int(r["matched"]) for r in records):
                for k in ("grid", "local", "track"):
                    x, y = [
                        np.array([float(r[col]) for r in records])
                        for col in (k, k + "_ref")
                    ]
                    contrast(rep, arm, A, 20, k, x, y, "motion")
                    if arm == primary:
                        paired_motion[rep, k] = (x, y)
    for k in ("grid", "local", "track"):
        if all((rep, k) in paired_motion for rep in (1, 2)):
            x, y = np.mean([paired_motion[rep, k] for rep in (1, 2)], axis=0)
            contrast("both", primary, A, 20, k, x, y, "motion")
    probe_map = {(int(r["rep"]), r["arm"], int(r["id"])): r for r in probes}
    for rep, arm, ref in (
        (1, B, "D2"),
        (1, M, "D2"),
        (1, B, M),
        (1, B, "C1_120"),
        (1, "D2", "D1"),
        (2, primary, A),
    ):
        if (rep, ref, ids[0]) not in probe_map:
            continue
        for k in PROBE:
            x, y = [
                np.asarray([float(probe_map[rep, a, pid][k]) for pid in ids])
                for a in (arm, ref)
            ]
            contrast(rep, arm, ref, "block7+", k, x, y, "probe")
    for arm, scale in (("D2", 1.0), (M, 1.12), (B, 1.2)):
        curve.append(
            dict(
                arm=arm,
                scale=scale,
                **{k: float(v(1, arm, 20, k).mean()) for k in MAIN + CLIP},
                total_hits=int(v(1, arm, 20, "clip_hits").sum()),
            )
        )
    for point in curve:
        point["nondominated"] = not any(
            all(other[k] >= point[k] for k in MAIN)
            and any(other[k] > point[k] for k in MAIN)
            for other in curve
        )
    for name, data in (
        ("means.csv", means),
        ("summary.csv", statistics),
        ("paired.csv", paired),
        ("interaction.csv", interaction),
        ("pareto.csv", curve),
    ):
        write(out, name, data)
    return statistics


if __name__ == "__main__":
    decision = json.loads((OUT / "decision.json").read_text(encoding="utf-8"))
    rows, motion, checks, probes = [
        table(OUT / name)
        for name in ("segments.csv", "motion.csv", "checks.csv", "probe-videos.csv")
    ]
    reconstructed = decide(rows, motion, checks, decision["policy"])
    assert reconstructed == decision
    results = summarize(OUT, rows, motion, probes, decision["primary"])
    print(decision["branch"], decision["primary"], len(results), "paired intervals")
