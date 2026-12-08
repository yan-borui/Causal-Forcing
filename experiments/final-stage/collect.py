"""Join all archived and new measurements by seed, prompt, method and frame window."""

import csv
import gzip
from pathlib import Path

import numpy as np

from offline import MIX, REFERENCE, source, table
from protocol import (
    BASE,
    CAMERA,
    FACTORS,
    HELD,
    REF,
    folder,
    identity,
    load,
    prompts,
    verify,
)

OUT = BASE / "summary"
TIMES = (0, 10, 20)


def write(name, rows):
    dest = OUT / name
    tmp = dest.with_suffix(".part")
    opener = gzip.open if name.endswith(".gz") else open
    with opener(tmp, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)


def indexes():
    archived = {}
    for r in table("clip-by-video.csv"):
        if r["variant"] == "full":
            key = int(r["id"]), r["method"]
            assert key not in archived and int(r["frames"]) == 6
            archived[key] = (int(r["seed"]), float(r["margin"]), int(r["hits"]))
    assert len(archived) == 100
    for r in table("by-video.csv"):
        if r["variant"] == "full":
            assert archived[int(r["id"]), r["method"]] == (
                int(r["seed"]),
                float(r["late_margin"]),
                int(r["late_hits"]),
            )
    scores = {
        (int(r["id"]), r["method"], int(r["start"])): r
        for r in table("per-video-segments.csv")
    }
    costs = {(int(r["id"]), r["method"]): r for r in table("video-costs.csv")}
    assert len(scores) == 240 and len(costs) == 80
    return archived, scores, costs


def segments(rep, p, arm, ids, refs, offline):
    pid = p["id"]
    ident = identity(rep, p, arm)
    stem = f"{pid}-{arm}"
    historical = rep == 1 and arm in REF
    if historical:
        score_root = MIX if arm == "mixture" else HELD / "output"
        raw = {
            name: load(score_root / "scores" / name / (stem + ".json"))
            for name in ("subject", "quality", "motion")
        }
        for rec in raw.values():
            verify(rec, p, arm)
        clip_seed, margin, hits = refs[0][pid, arm]
        assert clip_seed == p["seed"]
    else:
        record = load(folder(rep) / "metrics" / (stem + ".json"))
        assert all(record[k] == v for k, v in ident.items())
        raw = record["raw"]
        clip = raw["clip"]
        verify(clip, p, arm)
        assert clip["text_ids"] == ids and clip["frames"] == [
            0,
            320,
            352,
            384,
            416,
            448,
            479,
        ]
        scores = np.asarray(clip["cosines"]["full"], dtype=float)
        assert scores.shape == (7, 20)
        j = ids.index(pid)
        delta = scores[1:, j] - np.delete(scores[1:], j, axis=1).max(1)
        margin, hits = float(np.mean(100 * delta)), int((delta > 0).sum())
    assert len(raw["quality"]["musiq"]) == len(raw["subject"]["global_anchor"]) == 480
    assert np.asarray(raw["motion"]["flow_top5_px"]).shape == (3, 79)
    root, key = source(rep, p, arm)
    meta = load(root / "meta" / (key + ".json"))
    verify(meta, p, arm)
    if historical and arm != "mixture":
        cost = refs[2][pid, arm]
        assert int(cost["seed"]) == p["seed"]
        peak = float(cost["dit_peak_mib"])
    else:
        peak = meta["dit_peak_mib"]
    result = []
    for j, t in enumerate(TIMES):
        vals = [
            100 * raw["subject"]["segments"][j]["subject"],
            raw["quality"]["segments"][j]["musiq"],
            raw["motion"]["segments"][j]["flow_top5_px"],
        ]
        if historical and arm != "mixture":
            r = refs[1][pid, arm, t]
            assert int(r["seed"]) == p["seed"]
            assert vals == [float(r[k]) for k in ("subject_pct", "musiq", "flow_px")]
        assert np.isfinite([*vals, margin, peak]).all()
        color = offline["segments"][j]
        result.append(
            dict(
                **ident,
                start=t,
                dino=vals[0],
                musiq=vals[1],
                raft=vals[2],
                clip_margin=margin if t == 20 else "",
                clip_hits=hits if t == 20 else "",
                dit_mib=peak,
                exact_all=offline["exact_all"],
                **color,
            )
        )
    return result


def track_means(a, b, strict=False):
    pairs = [
        (x, y) for x, y in zip(a, b) if x and y and (not strict or (x[0] and y[0]))
    ]
    if not pairs:
        return dict(
            matched=0,
            grid="",
            grid_ref="",
            local="",
            local_ref="",
            track="",
            track_ref="",
        )
    current, ref = np.asarray(pairs).mean(0)[:, 1:4]
    return dict(
        matched=len(pairs),
        grid=current[0],
        grid_ref=ref[0],
        local=current[1],
        local_ref=ref[1],
        track=current[2],
        track_ref=ref[2],
    )


def observations(rep, p, arms, records, motion, cameras):
    # Use coincident frames for each contrast. The main pane uses one frame
    # mask shared by the nine methods, unchanged by the optional D1 follow-up.
    baseline = records["attention"]
    for arm in arms:
        row = records[arm]
        for strict in (False, True):
            a, b = [v["tracks"]["20"]["samples"] for v in (row, baseline)]
            assert len(a) == len(b) == 79
            motion.append(
                dict(
                    **identity(rep, p, arm),
                    strict=int(strict),
                    valid=sum(r is not None for r in a),
                    **track_means(a, b, strict),
                )
            )
    if p["source_line"] not in CAMERA:
        return
    target, field, factor = CAMERA[p["source_line"]]
    for t in TIMES:
        samples = {arm: records[arm]["tracks"][str(t)]["samples"] for arm in arms}
        col = baseline["track_fields"].index(field)
        masks = {
            arm: {j for j, r in enumerate(v) if r and r[0]}
            for arm, v in samples.items()
        }
        shared = set.intersection(*(v for arm, v in masks.items() if arm != "D1"))
        for arm in arms:
            pools = [("paired", masks[arm] & masks["attention"])]
            if rep == 1 and arm != "D1":
                pools.append(("common9", shared))
            for pool, indices in pools:
                idx = sorted(indices)
                a, b = [
                    np.asarray([factor * samples[k][i][col] for i in idx])
                    for k in (arm, "attention")
                ]
                directional = target != "static" and len(idx) > 0
                cameras.append(
                    dict(
                        **identity(rep, p, arm),
                        start=t,
                        target=target,
                        field=field,
                        pool=pool,
                        n=len(idx),
                        mean=a.mean() if idx else "",
                        median=np.median(a) if idx else "",
                        reference=b.mean() if idx else "",
                        median_ref=np.median(b) if idx else "",
                        positive=(a > 0).mean() if directional else "",
                        positive_ref=(b > 0).mean() if directional else "",
                    )
                )


def probes(rep, p, arm, checks, videos, layers, detail):
    ident = identity(rep, p, arm)
    filename = f"{p['id']}-{arm}.json"
    check, data = [load(folder(rep) / d / filename) for d in ("checks", "probes")]
    assert all(o[k] == v for o in [check, data] for k, v in ident.items())
    assert (
        check["scale"] == FACTORS[arm]
        and check["frames"] == 489
        and check["calls"] == 205
    )
    if rep == 2 and arm == "attention":
        assert check["reference"] and check["prefix_equal"] is None
    else:
        assert check["prefix_equal"] and check["noise_equal"]
    ds = arm.startswith(("D1", "D2"))
    assert (check["gap"], check["pc"], check["rolls"]) == (
        (3 if arm == "D1" else 0, 0, 1020) if ds else (None, 510, 0)
    )
    assert check["scaled"] == ([1020, 1020, 0, 0, 0] if FACTORS[arm] != 1 else [0] * 5)
    checks.append(
        {k: v for k, v in check.items() if k != "scaled"}
        | {f"step{i}": n for i, n in enumerate(check["scaled"])}
    )
    residual = np.asarray(data["residual"])
    z = np.asarray(data["latent"], dtype=float)
    attn = np.asarray(data["mass"])
    assert data["layers"] == [0, 14, 29] and residual.shape == (41, 5, 3, 4)
    assert z.shape == (41, 2) and attn.shape == (41, 3, 5)
    assert (
        np.isfinite(residual).all()
        and np.isfinite(z[1:]).all()
        and np.isfinite(attn).all()
    )
    assert np.allclose(
        residual[..., 2] / (residual[..., 0] + 1e-6), residual[..., 3], rtol=1e-6
    )
    for idx, layer in enumerate(data["layers"]):
        for block in range(41):
            for step in range(5):
                r = residual[block, step, idx]
                # Only the clean read carries attention. One latent record per
                # block is attached to layer 0, denoising step 3.
                detail.append(
                    dict(
                        **ident,
                        block=block,
                        step=step,
                        layer=layer,
                        **dict(zip(data["residual_columns"], r)),
                        **dict(
                            zip(
                                data["mass_columns"],
                                attn[block, idx] if step == 4 else [""] * 5,
                            )
                        ),
                        cos_0_3=z[block, 0] if step == 3 and idx == 0 else "",
                        adjacent_l2=z[block, 1]
                        if step == 3 and idx == 0 and block > 0
                        else "",
                    )
                )
    for idx, layer in enumerate([*data["layers"], "mean"]):
        at = slice(None) if layer == "mean" else slice(idx, idx + 1)
        x = residual[7:, :, at, :]
        masses = attn[7:, at, :].mean((0, 1))
        values = dict(
            **ident,
            layer=layer,
            rho01=x[:, :2, :, 3].mean(),
            rho01_raw=(x[:, :2, :, 1] / (x[:, :2, :, 0] + 1e-6)).mean(),
            **{f"rho{i}": x[:, i, :, 3].mean() for i in range(5)},
            cos_0_3=z[7:, 0].mean(),
            adjacent_l2=z[7:, 1].mean(),
            **dict(zip(data["mass_columns"], masses)),
        )
        (videos if layer == "mean" else layers).append(values)


def collect(groups, full):
    refs = indexes()
    segments_all, motion, cameras, checks, videos, layers, detail = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    support = dict(archived=0, filled=0)
    for rep, arms in groups.items():
        rows = prompts(rep)
        ids = [p["id"] for p in rows]
        for p in rows:
            records = {}
            for arm in arms:
                historical = rep == 1 and arm in REF
                root = REFERENCE if historical else folder(rep)
                offline = load(root / "offline" / f"{p['id']}-{arm}.json")
                assert all(offline[k] == v for k, v in identity(rep, p, arm).items())
                records[arm] = offline
                segments_all.extend(segments(rep, p, arm, ids, refs, offline))
                if historical:
                    for rec in offline["tracks"].values():
                        support["archived" if rec["archived"] else "filled"] += 1
                else:
                    probes(rep, p, arm, checks, videos, layers, detail)
            observations(rep, p, arms, records, motion, cameras)
    print("REFERENCE", support, flush=True)
    print(
        "COLLECTED",
        len(segments_all),
        "segments",
        len(checks),
        "records",
        len(detail),
        "probe rows",
        flush=True,
    )
    if full:
        for name, data in (
            ("segments.csv", segments_all),
            ("motion.csv", motion),
            ("camera.csv", cameras),
            ("checks.csv", checks),
            ("probe-videos.csv", videos),
            ("probe-layers.csv", layers),
            ("probes.csv.gz", detail),
        ):
            write(name, data)
    return segments_all, motion, checks, videos
