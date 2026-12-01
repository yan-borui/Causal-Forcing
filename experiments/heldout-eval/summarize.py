"""Rebuild independent-test comparisons directly from the 240 original score files."""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
OUT = BASE / "output"
ARMS = ("causal_sliding", "attention", "capped", "causal_official_long")
BRANCH = dict(
    causal_sliding="sliding",
    attention="deep",
    capped="deep",
    causal_official_long="official",
)
METRICS = (
    ("subject", "subject", "subject_pct", 100),
    ("quality", "musiq", "musiq", 1),
    ("motion", "flow_top5_px", "flow_px", 1),
)
COMPARISONS = (
    ("capped", "causal_sliding"),
    ("capped", "attention"),
    ("capped", "causal_official_long"),
    ("attention", "causal_sliding"),
    ("attention", "causal_official_long"),
)


def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def itemfile(row, method, category):
    stem = f"{row['id']:03d}-{method}" if BRANCH[method] == "deep" else str(row["seed"])
    suffix = ".mp4" if category == "videos" else ".json"
    return BASE / BRANCH[method] / "output" / category / (stem + suffix)


def audit_and_scores(prompts):
    segments, verification, cost = [], [], []
    values = np.zeros((len(prompts), len(ARMS), 3, 3))
    labels = read(BASE / "labels.json")
    for i, p in enumerate(prompts):
        pid, seed = p["id"], p["seed"]
        pair = read(BASE / f"deep/output/meta/{pid:03d}-pair.json")
        native = read(itemfile(p, "attention", "meta"))
        if (pair["id"], pair["seed"], set(pair["checked"])) != (
            pid,
            seed,
            {"capped", "attention"},
        ):
            raise ValueError(f"Unmatched reference metadata for {pid}")
        for j, arm in enumerate(ARMS):
            meta = read(itemfile(p, arm, "meta"))
            if (meta["id"], meta["seed"], meta["method"], meta["frames"]) != (
                pid,
                seed,
                arm,
                489,
            ):
                raise ValueError(f"Video identity mismatch for {pid} {arm}")
            if meta["initial_noise_sample"] != native["initial_noise_sample"]:
                raise ValueError(f"Noise mismatch for {pid} {arm}")
            if BRANCH[arm] == "deep":
                record = pair["checked"][arm]
                prefix = record["exact_prefix"]
                if (
                    record["seed"],
                    record["same_noise_sample"],
                    record["events"],
                    meta["cache_tokens"],
                    meta["old_tokens"],
                ) != (seed, True, 510, [24960, 24960], [3120, 3120]):
                    raise ValueError(f"Deep cache invariants differ for {pid} {arm}")
                max_abs = 0.0 if prefix else None
            elif arm == "causal_sliding":
                prefix, max_abs = meta["prefix_exact"], meta["prefix_max_abs"]
                if (
                    meta["window_latents"],
                    meta["sink_latents"],
                    len(meta["cache_by_block"]),
                ) != (21, 0, 41):
                    raise ValueError(f"Native window mismatch for {pid}")
            else:
                prefix, max_abs = (
                    meta["prefix_exact_vs_five_second"],
                    meta["prefix_max_abs_vs_five_second"],
                )
                if meta["weight_key"] != "generator_ema" or not np.isfinite(max_abs):
                    raise ValueError(f"Official EMA reference mismatch for {pid}")
            if arm != "causal_official_long" and (not prefix or max_abs != 0):
                raise ValueError(f"Five-second model prefix mismatch for {pid} {arm}")
            verification.append(
                dict(
                    id=pid,
                    seed=seed,
                    method=arm,
                    noise_matches=True,
                    exact_prefix=prefix,
                    max_abs=max_abs,
                    frames=meta["frames"],
                )
            )
            timing = dict(
                id=pid,
                seed=seed,
                method=arm,
                generation_s=meta["elapsed_seconds"],
                before_decode_s=meta.get("predecode_seconds", meta.get("dit_seconds")),
                dit_peak_mib=meta.get(
                    "dit_peak_mib", meta.get("dit_peak_allocated_mib")
                ),
                vae_peak_mib=meta.get(
                    "vae_peak_mib", meta.get("vae_peak_allocated_mib")
                ),
            )
            for k, (stage, key, _, scale) in enumerate(METRICS):
                score = read(OUT / f"scores/{stage}/{pid:03d}-{arm}.json")
                if (
                    score["id"],
                    score["seed"],
                    score["method"],
                    len(score["segments"]),
                ) != (pid, seed, arm, 3):
                    raise ValueError(f"Score identity mismatch for {pid} {arm} {stage}")
                y = np.array([w[key] for w in score["segments"]], dtype=float)
                detail = np.asarray(
                    score["global_anchor"] if stage == "subject" else score[key],
                    dtype=float,
                )
                if (
                    detail.shape != ((3, 79) if stage == "motion" else (480,))
                    or not np.isfinite(detail).all()
                    or not np.isfinite(y).all()
                ):
                    raise ValueError(
                        f"Score detail coverage mismatch for {pid} {arm} {stage}"
                    )
                if stage != "subject" and not np.allclose(
                    detail.reshape(3, -1).mean(axis=1), y, atol=2e-5, rtol=0
                ):
                    raise ValueError(
                        f"Segment reduction mismatch for {pid} {arm} {stage}"
                    )
                values[i, j, :, k] = y * scale
                timing[stage + "_s"] = score["seconds"]
            cost.append(timing)
            for w in range(3):
                segments.append(
                    dict(
                        id=pid,
                        source_line=p["source_line"],
                        seed=seed,
                        label=labels[str(pid)],
                        stratum=p["stratum"],
                        method=arm,
                        start=10 * w,
                        end=10 * (w + 1),
                        **{m[2]: values[i, j, w, k] for k, m in enumerate(METRICS)},
                    )
                )
    save("per-video-segments.csv", segments)
    save("pair-verification.csv", verification)
    save("video-costs.csv", cost)
    return values, cost


def study_cost(cost):
    with (OUT / "gpu.csv").open(encoding="utf-8", newline="") as stream:
        monitor = [
            r
            for r in csv.reader(stream, skipinitialspace=True)
            if r and r[0][0].isdigit()
        ]
    if not monitor:
        raise ValueError("No GPU monitoring records")
    phases = []
    for line in (BASE / "phases.tsv").read_text().splitlines():
        stamp, name = line.split(" ", 1)
        phases.append((datetime.fromisoformat(stamp), name))
    measured = [
        (start, end)
        for (start, name), (end, next_name) in zip(phases, phases[1:])
        if name != "scored" and next_name != "preparing"
    ]
    result = dict(
        n_videos=len(cost),
        generation_hours=sum(r["generation_s"] for r in cost) / 3600,
        scoring_hours=sum(r[k + "_s"] for r in cost for k, *_ in METRICS) / 3600,
        first_phase=phases[0][0].isoformat(),
        last_phase=phases[-1][0].isoformat(),
        phase_elapsed_hours=sum(
            (end - start).total_seconds() for start, end in measured
        )
        / 3600,
        monitor_samples=len(monitor),
        peak_gpu_mib=max(float(r[2]) for r in monitor),
        peak_temperature_c=max(float(r[5]) for r in monitor),
    )
    (OUT / "resources.json").write_text(json.dumps(result, indent=2) + "\n")
    groups = {
        arm: {r["id"]: r for r in cost if r["method"] == arm}
        for arm in ("attention", "capped")
    }
    ids = sorted(groups["attention"])
    if ids != sorted(groups["capped"]) or len(ids) != 20:
        raise ValueError("Unpaired timing records")
    draws = np.random.default_rng(20261130).integers(0, len(ids), (20000, len(ids)))
    differences = []
    for metric in ("generation_s", "before_decode_s", "dit_peak_mib", "vae_peak_mib"):
        reference = np.array([groups["attention"][pid][metric] for pid in ids])
        candidate = np.array([groups["capped"][pid][metric] for pid in ids])
        d = candidate - reference
        lo, hi = np.quantile(d[draws].mean(axis=1), [0.025, 0.975])
        differences.append(
            dict(
                metric=metric,
                n=len(ids),
                deep=reference.mean(),
                capped=candidate.mean(),
                delta=d.mean(),
                ci_low=lo,
                ci_high=hi,
                pct_of_mean_deep=100 * d.mean() / reference.mean(),
                native_generated_first=d[::2].mean(),
                capped_generated_first=d[1::2].mean(),
            )
        )
    save("paired-costs.csv", differences)


def compare(prompts, scores):
    n = len(prompts)
    draws = np.random.default_rng(20261130).integers(0, n, (20000, n))
    group_keys = sorted({r["stratum"] for r in prompts})
    strata = [
        np.array([i for i, p in enumerate(prompts) if p["stratum"] == group])
        for group in group_keys
    ]
    generator = np.random.default_rng(20261130)
    fixed_mix = np.concatenate(
        [generator.choice(ix, size=(20000, len(ix))) for ix in strata], axis=1
    )
    means, results, paired, groups = [], [], [], []
    for j, arm in enumerate(ARMS):
        for w in range(3):
            for k, (_, _, key, _) in enumerate(METRICS):
                v = scores[:, j, w, k]
                lo, hi = np.quantile(v[draws].mean(axis=1), [0.025, 0.975])
                means.append(
                    dict(
                        method=arm,
                        start=10 * w,
                        end=10 * (w + 1),
                        metric=key,
                        n=n,
                        mean=v.mean(),
                        ci_low=lo,
                        ci_high=hi,
                    )
                )
    for arm, reference in COMPARISONS:
        delta = scores[:, ARMS.index(arm)] - scores[:, ARMS.index(reference)]
        for w in range(3):
            for i, prompt in enumerate(prompts):
                paired.append(
                    dict(
                        id=prompt["id"],
                        seed=prompt["seed"],
                        stratum=prompt["stratum"],
                        method=arm,
                        reference=reference,
                        start=10 * w,
                        end=10 * (w + 1),
                        **{m[2]: delta[i, w, k] for k, m in enumerate(METRICS)},
                    )
                )
            for k, (_, _, key, _) in enumerate(METRICS):
                d = delta[:, w, k]
                lo, hi = np.quantile(d[draws].mean(axis=1), [0.025, 0.975])
                flo, fhi = np.quantile(d[fixed_mix].mean(axis=1), [0.025, 0.975])
                results.append(
                    dict(
                        method=arm,
                        reference=reference,
                        start=10 * w,
                        end=10 * (w + 1),
                        metric=key,
                        n=n,
                        delta=d.mean(),
                        ci_low=lo,
                        ci_high=hi,
                        fixed_mix_low=flo,
                        fixed_mix_high=fhi,
                        median=np.median(d),
                        positive=int((d > 0).sum()),
                        negative=int((d < 0).sum()),
                        ties=int((d == 0).sum()),
                    )
                )
                if w == 2:
                    for group, ix in zip(group_keys, strata):
                        groups.append(
                            dict(
                                method=arm,
                                reference=reference,
                                stratum=group,
                                metric=key,
                                n=len(ix),
                                delta=d[ix].mean(),
                                positive=int((d[ix] > 0).sum()),
                            )
                        )
    save("means.csv", means)
    save("paired-differences.csv", results)
    save("per-prompt-differences.csv", paired)
    save("tail-by-stratum.csv", groups)
    tail = [r for r in paired if r["start"] == 20]
    ranked = sorted(
        (r for r in tail if (r["method"], r["reference"]) == ("capped", "attention")),
        key=lambda r: (-r["subject_pct"], r["id"]),
    )
    motion = sorted(
        (
            r
            for r in tail
            if (r["method"], r["reference"]) == ("attention", "causal_official_long")
        ),
        key=lambda r: (-r["flow_px"], r["id"]),
    )
    selected = dict(
        largest_subject=[r["id"] for r in ranked[:3]],
        smallest_subject=[r["id"] for r in ranked[-2:][::-1]],
        largest_motion_gap=[r["id"] for r in motion[:4]],
    )
    (OUT / "case-selection.json").write_text(json.dumps(selected, indent=2) + "\n")


if __name__ == "__main__":
    if (BASE / "run.status").read_text().strip() != "0":
        raise ValueError(
            "The generation and scoring process has not exited successfully"
        )
    prompts = read(BASE / "prompts_heldout.json")
    if len(prompts) != 20 or len({r["seed"] for r in prompts}) != 20:
        raise ValueError("Expected twenty paired held-out prompts")
    scores, costs = audit_and_scores(prompts)
    compare(prompts, scores)
    study_cost(costs)
    print(
        "Verified 80 videos, 20 prompt clusters and 240 original scores; rebuilt three-window comparisons."
    )
