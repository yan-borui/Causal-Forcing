"""Diagnostic contact sheets from the measured MP4s. No new synthesis or re-encoding."""

import csv

import cv2
import numpy as np

from offline import source
from protocol import BASE, load, prompts, save

SUMMARY = BASE / "summary"
TARGET = BASE / "panels"
B, M = "D2+C1_120", "D2+C1_112"
NAMES = {
    "attention": "Original",
    "D2": "D2",
    "D2+C1_120": "D2 + 1.20",
    "D2+C1_112": "D2 + 1.12",
}
WHITE, GRAY, GOLD, TEAL = (
    (245, 244, 237),
    (177, 171, 157),
    (80, 192, 255),
    (184, 218, 69),
)


def rows(filename):
    with (SUMMARY / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def label(canvas, x, y, text, color=WHITE, size=0.55, width=1):
    cv2.putText(
        canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, width, cv2.LINE_AA
    )


def images(rep, p, arm, frames, size):
    folder, stem = source(rep, p, arm)
    video = cv2.VideoCapture(str(folder / "videos" / (stem + ".mp4")))
    result = []
    try:
        for idx in frames:
            assert (
                video.set(cv2.CAP_PROP_POS_FRAMES, idx)
                and video.get(cv2.CAP_PROP_POS_FRAMES) == idx
            )
            ok, img = video.read()
            assert ok and img.shape == (480, 832, 3)
            result.append(cv2.resize(img, size, interpolation=cv2.INTER_AREA))
    finally:
        video.release()
    return result


def write(canvas, name):
    tmp = TARGET / (name + ".part.jpg")
    assert cv2.imwrite(str(tmp), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    tmp.replace(TARGET / (name + ".jpg"))


def cases(pid, reason, primary, score, delta):
    methods = [(1, "attention"), (1, M), (1, B), (2, "attention"), (2, primary)]
    frames = [0, 320, 384, 448, 479]
    w, h, x0 = 260, 150, 184
    canvas = np.full((5 * (h + 8) + 110, x0 + 5 * (w + 3) + 16, 3), 24, np.uint8)
    label(
        canvas,
        18,
        33,
        f"M{pid - 1000:03d}   /   {reason}    |    paired DINO change {delta:+.2f} pp",
        WHITE,
        0.76,
        2,
    )
    for col, frame in enumerate(frames):
        label(
            canvas,
            x0 + (w + 3) * col,
            69,
            f"{frame / 16:.2f} s    f{frame}",
            GRAY,
            0.51,
        )
    for i, (rep, arm) in enumerate(methods):
        p = next(p for p in prompts(rep) if p["id"] == pid)
        y = 82 + i * (h + 8)
        label(
            canvas, 16, y + 32, NAMES[arm], GOLD if arm == primary else WHITE, 0.65, 2
        )
        label(canvas, 16, y + 59, f"seed {p['seed']}", GRAY)
        s = score[rep, pid, arm]
        label(canvas, 16, y + 94, "DINO  %.2f" % float(s["dino"]), WHITE, 0.48)
        label(canvas, 16, y + 117, "RAFT  %.1f px" % float(s["raft"]), WHITE, 0.48)
        label(canvas, 16, y + 139, "CLIP  %s/6" % s["clip_hits"], WHITE, 0.48)
        for col, img in enumerate(images(rep, p, arm, frames, (w, h))):
            x = x0 + col * (w + 3)
            canvas[y : y + h, x : x + w] = img
    write(canvas, f"M{pid - 1000:03d}")


def tradeoff(pid, score):
    p = next(p for p in prompts(1) if p["id"] == pid)
    points = rows("pareto.csv")
    canvas = np.full((800, 1490, 3), 24, np.uint8)
    label(canvas, 24, 39, "Late motion and image quality", WHITE, 0.86, 2)
    label(canvas, 24, 73, "20 prompts   /   first seed   /   20-30 s", GRAY, 0.57)
    label(
        canvas,
        700,
        39,
        f"M{pid - 1000:03d}   /   largest 1.20 MUSIQ gain among RAFT drops",
        WHITE,
        0.72,
        2,
    )
    label(canvas, 700, 73, "Matched frames at 20.0, 24.0 and 29.94 seconds", GRAY, 0.57)
    ref = [r for (rep, _, arm), r in score.items() if rep == 1 and arm == "attention"]
    assert len(ref) == 20
    original = {
        k: np.mean([float(r[k]) for r in ref]) for k in ("raft", "musiq", "dino")
    }
    original["arm"] = "attention"
    data = points + [original]
    limits = {}
    for k, pad in (("raft", 3), ("musiq", 1.2)):
        vals = [float(r[k]) for r in data]
        limits[k] = (np.floor(min(vals) - pad), np.ceil(max(vals) + pad))

    def xy(r):
        fx, fy = [(float(r[k]) - lo) / (hi - lo) for k, (lo, hi) in limits.items()]
        return int(92 + 498 * fx), int(504 - 355 * fy)

    for k, (lo, hi) in limits.items():
        for t in np.linspace(lo, hi, 5):
            pix = (t - lo) / (hi - lo)
            if k == "raft":
                x = int(92 + pix * 498)
                cv2.line(canvas, (x, 149), (x, 504), (55, 55, 55), 1)
                label(canvas, x - 16, 532, f"{t:.1f}", GRAY, 0.47)
            else:
                y = int(504 - pix * 355)
                cv2.line(canvas, (92, y), (590, y), (55, 55, 55), 1)
                label(canvas, 31, y + 5, f"{t:.1f}", GRAY, 0.47)
    label(canvas, 30, 124, "MUSIQ", GRAY)
    label(canvas, 244, 570, "RAFT (px / pair)", GRAY)
    for left, right in zip(points, points[1:]):
        cv2.line(canvas, xy(left), xy(right), TEAL, 2, cv2.LINE_AA)
    for i, r in enumerate(data):
        color = GOLD if i == 3 else TEAL
        x, y = xy(r)
        cv2.circle(canvas, (x, y), 14, color, -1, cv2.LINE_AA)
        label(canvas, x - 6, y + 6, str(i + 1), (24, 24, 24), 0.55, 2)
        label(
            canvas, 40, 639 + i * 36, f"{i + 1}    {NAMES[r['arm']]:12s}", color, 0.54
        )
        for j, k in enumerate(("raft", "musiq", "dino")):
            xx = 265 + j * 119
            if i == 0:
                label(canvas, xx, 606, k.upper(), GRAY, 0.48)
            label(canvas, xx, 639 + i * 36, f"{float(r[k]):.2f}", color)
        y0 = 104 + i * 171
        label(canvas, 649, y0 + 81, str(i + 1), color, 0.8, 2)
        for j, img in enumerate(images(1, p, r["arm"], [320, 384, 479], (260, 150))):
            x0 = 690 + j * 264
            canvas[y0 : y0 + 150, x0 : x0 + 260] = img
    write(canvas, "tradeoff")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    primary = load(SUMMARY / "decision.json")["primary"]
    score = {
        (int(r["rep"]), int(r["id"]), r["arm"]): r
        for r in rows("segments.csv")
        if r["start"] == "20"
    }
    diffs = {(int(r["rep"]), int(r["id"]), r["arm"]): r for r in rows("paired.csv")}
    ids = [p["id"] for p in prompts(1)]
    changes = {
        pid: float(
            np.mean([float(diffs[rep, pid, primary]["dino_20"]) for rep in (1, 2)])
        )
        for pid in ids
    }
    ranking = sorted(ids, key=lambda pid: (changes[pid], pid))
    negative = [pid for pid in ids if float(diffs[1, pid, B]["raft_20"]) < 0]
    highlight = max(negative, key=lambda pid: float(diffs[1, pid, B]["musiq_20"]))
    for pid, reason in [
        (ranking[0], "Lowest paired DINO change"),
        (ranking[-1], "Highest paired DINO change"),
    ]:
        cases(pid, reason, primary, score, changes[pid])
    tradeoff(highlight, score)
    save(
        SUMMARY / "cases.json",
        dict(
            primary=primary,
            min_dino=ranking[0],
            max_dino=ranking[-1],
            dino_changes=changes,
            max_musiq_among_raft_drops_120=highlight,
        ),
    )
    print("PANELS", ranking[0], ranking[-1], highlight)
