"""Paired 20–30 second tracks, color range, repeated frames and comparison strips."""

import csv
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "cache-analysis"))
from image_motion import score_video


BASE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ["CF_ROOT"])
OLD = ROOT / "runs/cache-stage-20261207"
REF = ROOT / "runs/segment-pilot-20261124/output"
ARMS = ("attention", "D2+C1_120")
FRAMES = (320, 352, 384, 416, 448, 479)
FOCUS = (1, 11, 79, 74)


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def table(name, rows):
    dest = BASE / "diagnostic" / name
    tmp = dest.with_suffix(".part")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)


def inspect_frames(video, focus):
    cap = cv2.VideoCapture(str(video))
    images, mad, color = [], [], []
    previous = None
    try:
        assert (
            cap.set(cv2.CAP_PROP_POS_FRAMES, 320)
            and cap.get(cv2.CAP_PROP_POS_FRAMES) == 320
        )
        for index in range(320, 480):
            ok, frame = cap.read()
            assert ok and frame.shape == (480, 832, 3)
            if previous is not None:
                mad.append(float(np.mean(cv2.mean(cv2.absdiff(previous, frame))[:3])))
            previous = frame
            if index % 8 == 0:
                blue, green, red = cv2.split(frame)
                span = np.maximum(np.maximum(blue, green), red) - np.minimum(
                    np.minimum(blue, green), red
                )
                color.append((span.mean() / 255, 100 * (span >= 250).mean()))
            if focus and index in FRAMES:
                images.append(
                    cv2.resize(frame, (364, 210), interpolation=cv2.INTER_AREA)
                )
    finally:
        cap.release()
    assert len(color) == 20 and len(mad) == 159
    spread, extreme = np.mean(color, axis=0)
    return dict(
        rgb_span=spread,
        extreme_pct=extreme,
        exact=sum(x == 0 for x in mad),
        min_mad=min(mad),
        median_mad=float(np.median(mad)),
    ), images


def sheet(pid, images):
    # Each time pair has the original on top, then the 1.20 combination.
    w, h, left = 364, 210, 140
    canvas = np.full((2 * (2 * h + 38) + 44, left + 3 * w + 12, 3), 23, np.uint8)

    def label(text, x, y, scale=0.56, color=(236, 236, 236)):
        cv2.putText(
            canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA
        )

    label(f"{pid:03d}   |   20-30 s   |   matched frames at 16 fps", 16, 28, 0.72)
    for i, index in enumerate(FRAMES):
        x, y = left + (i % 3) * w, 44 + (i // 3) * (2 * h + 38)
        label(
            f"{index / 16:.2f} s   /   f{index}", x + 5, y + 22, 0.53, (177, 217, 235)
        )
        for j, arm in enumerate(ARMS):
            t = y + 30 + j * h
            if i % 3 == 0:
                label(("Original", "D2 + 1.20")[j], 12, t + h // 2)
            canvas[t : t + h, x : x + w] = images[arm][i]
    assert cv2.imwrite(
        str(BASE / "panels" / f"{pid:03d}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 93]
    )


def measure(prompt):
    pid, seed = prompt["id"], prompt["seed"]
    assert seed == 24000 + pid
    output = BASE / "diagnostic" / f"{pid:03d}.json"
    if output.exists():
        return read(output)
    tracks, colors, images = {}, {}, {}
    for arm in ARMS:
        origin = REF if arm == "attention" else OLD / "output"
        stem = f"{pid:03d}-{arm}"
        meta = read(origin / "meta" / (stem + ".json"))
        assert (meta["id"], meta["seed"], meta["frames"], meta["method"]) == (
            pid,
            seed,
            489,
            arm,
        )
        video = origin / "videos" / (stem + ".mp4")
        tracks[arm] = score_video(arm, pid, seed, source=video, start_frame=320)
        assert [r["from_frame"] for r in tracks[arm]] == list(range(320, 478, 2))
        colors[arm], images[arm] = inspect_frames(video, pid in FOCUS)
    if pid in FOCUS:
        sheet(pid, images)
    result = dict(id=pid, seed=seed, tracks=tracks, colors=colors)
    tmp = output.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False, default=lambda x: x.item()))
    tmp.replace(output)
    print("CPU", pid, colors, flush=True)
    return result


def summarize(records):
    comparison, stats = [], []
    for rec in records:
        pid = rec["id"]
        valid = [
            i for i in range(79) if all(rec["tracks"][a][i]["valid"] for a in ARMS)
        ]
        assert valid
        for arm in ARMS:
            track = rec["tracks"][arm]
            avg = {
                k: np.mean([track[i][k] for i in valid])
                for k in ("grid_px", "local_p90_px", "track_p90_px")
            }
            comparison.append(
                dict(
                    id=pid,
                    seed=rec["seed"],
                    arm=arm,
                    matched=len(valid),
                    **avg,
                    **rec["colors"][arm],
                )
            )
    table("motion.csv", comparison)
    n = len(records)
    draws = np.random.default_rng(20261130).integers(0, n, (20000, n))
    for metric in (
        "grid_px",
        "local_p90_px",
        "track_p90_px",
        "rgb_span",
        "extreme_pct",
        "exact",
        "median_mad",
    ):
        a, b = np.array([row[metric] for row in comparison]).reshape(n, 2).T
        diff = b - a
        lo, hi = np.quantile(diff[draws].mean(1), [0.025, 0.975])
        stats.append(
            dict(
                metric=metric,
                n=n,
                matched=sum(r["matched"] for r in comparison[::2]),
                attention=a.mean(),
                combo=b.mean(),
                delta=diff.mean(),
                low=lo,
                high=hi,
                negative=int((diff < 0).sum()),
            )
        )
    table("contrasts.csv", stats)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    rows = read(OLD / "reference/prompts.json")
    assert len(rows) == len({p["id"] for p in rows}) == 12
    summarize([measure(row) for row in rows[: int(sys.argv[1])]])
