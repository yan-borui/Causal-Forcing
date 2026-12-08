"""Read archived tracks where present. Only measure previously unobserved frame pairs."""

from collections import defaultdict
import csv
import sys

import cv2
import numpy as np

from image_motion import score_video
from protocol import (
    BASE,
    CAMERA,
    HELD,
    REF,
    ROOT,
    check_arm,
    folder,
    identity,
    load,
    prompts,
    save,
    verify,
)

REFERENCE = BASE / "reference"
MIX = ROOT / "runs/heldout-quota-ablation/output"


def table(name):
    with (REFERENCE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def source(rep, p, arm):
    if rep == 1 and arm in REF:
        if arm == "mixture":
            return MIX, f"{p['id']}-{arm}"
        if arm.startswith("causal"):
            return HELD / (
                "sliding" if arm == "causal_sliding" else "official"
            ) / "output", str(p["seed"])
        return HELD / "deep/output", f"{p['id']}-{arm}"
    return folder(rep), f"{p['id']}-{arm}"


def track_archive():
    tracks = defaultdict(list)
    for file in (
        "tracking-pairs.csv",
        "capped-tracking-pairs.csv",
        "mixture-tracks.csv",
    ):
        for r in table(file):
            tracks[int(r["id"]), r["method"], int(r["start"])].append(r)
    return tracks


def inspect(video):
    cap = cv2.VideoCapture(str(video))
    colors, exact, changes = [[] for _ in range(3)], [0] * 3, [[] for _ in range(3)]
    exact_all = 0
    previous = None
    try:
        assert (
            cap.get(cv2.CAP_PROP_FPS) == 16 and cap.get(cv2.CAP_PROP_FRAME_COUNT) == 489
        )
        for i in range(489):
            ok, bgr = cap.read()
            assert ok and bgr.shape == (480, 832, 3)
            segment = i // 160
            if previous is not None:
                mad = sum(cv2.mean(cv2.absdiff(previous, bgr))[:3]) / 3
                exact_all += int(mad == 0)
                if i < 480 and i % 160:
                    exact[segment] += int(mad == 0)
                    changes[segment].append(mad)
            previous = bgr
            if i < 480 and i % 8 == 0:
                b, g, r = cv2.split(bgr)
                span = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
                means = np.array(cv2.mean(bgr)[:3][::-1])
                colors[segment].append(
                    [
                        span.mean() / 255,
                        100 * (span >= 250).mean(),
                        100 * np.ptp(means) / 255,
                        *means,
                    ]
                )
    finally:
        cap.release()
    results = []
    for j in range(3):
        assert len(changes[j]) == 159 and len(colors[j]) == 20
        span, extreme, bias, r, g, b = np.mean(colors[j], axis=0)
        results.append(
            dict(
                rgb_span=span,
                extreme_pct=extreme,
                channel_bias_pct=bias,
                r=r,
                g=g,
                b=b,
                exact=exact[j],
                median_mad=float(np.median(changes[j])),
            )
        )
    return results, exact_all


def measure(rep, p, arm, archive, old_colors):
    pid = p["id"]
    base, stem = source(rep, p, arm)
    historical = rep == 1 and arm in REF
    dest = (REFERENCE if historical else folder(rep)) / "offline" / f"{pid}-{arm}.json"
    if dest.exists():
        return
    meta = load(base / "meta" / (stem + ".json"))
    verify(meta, p, arm)
    video = base / "videos" / (stem + ".mp4")
    segments, exact_all = inspect(video)
    tracks = {}
    for index, t in enumerate((0, 10, 20)):
        if (pid, arm, t) in old_colors and historical:
            r = old_colors[pid, arm, t]
            assert int(r["seed"]) == p["seed"]
            segments[index].update(
                rgb_span=float(r["mean_channel_range"]),
                extreme_pct=float(r["near_full_range_pct"]),
            )
        if t != 20 and p["source_line"] not in CAMERA:
            continue
        rows = archive.get((pid, arm, t)) if historical else None
        archived = bool(rows)
        if not rows:
            rows = score_video(
                arm,
                pid,
                p["seed"],
                source=video,
                start_frame=16 * t,
                with_transform=True,
            )
        assert [int(r["from_frame"]) for r in rows] == list(
            range(16 * t, 16 * t + 158, 2)
        )
        assert all(int(r["seed"]) == p["seed"] and r["method"] == arm for r in rows)
        samples = []
        for r in rows:
            if not int(r["valid"]):
                samples.append(None)
                continue
            q = float(r["inlier_fraction"]) >= 0.5 and int(r["min_fit_cells"]) >= 6
            samples.append(
                [int(q)]
                + [
                    float(r[k])
                    for k in (
                        "grid_px",
                        "local_p90_px",
                        "track_p90_px",
                        "center_dx_px",
                        "log_scale",
                    )
                ]
            )
        tracks[t] = dict(archived=archived, samples=samples)
    save(
        dest,
        dict(
            **identity(rep, p, arm),
            segments=segments,
            exact_all=exact_all,
            tracks=tracks,
            track_fields=[
                "strict",
                "grid_px",
                "local_p90_px",
                "track_p90_px",
                "center_dx_px",
                "log_scale",
            ],
        ),
    )
    print(
        "OFFLINE",
        rep,
        stem,
        exact_all,
        "exact, archived windows",
        sum(v["archived"] for v in tracks.values()),
        flush=True,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    rep, arm = int(sys.argv[1]), sys.argv[2]
    refs = arm == "archive"
    if not refs:
        check_arm(rep, arm)
    else:
        assert rep == 1
    archive = track_archive() if refs else {}
    colors = {
        (int(r["id"]), r["method"], int(r["start"])): r
        for r in table("per-video-color.csv")
    }
    for p in prompts(rep):
        for method in REF if refs else (arm,):
            measure(rep, p, method, archive, colors)
