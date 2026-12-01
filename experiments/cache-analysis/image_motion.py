"""Estimate dominant image motion on existing 20–30 s videos, separately from RAFT."""

import argparse
import csv
import json
import numpy as np

from quota_effects import OUT, PROJECT, save


WIDTH, HEIGHT = 416, 240
COLS, ROWS = 6, 4
XGRID = np.linspace(0, WIDTH, COLS + 1, dtype=int)
YGRID = np.linspace(0, HEIGHT, ROWS + 1, dtype=int)
GRID = np.array(
    [
        [(XGRID[j] + XGRID[j + 1] - 1) / 2, (YGRID[i] + YGRID[i + 1] - 1) / 2]
        for i in range(ROWS)
        for j in range(COLS)
    ]
)
METHODS = ("attention", "causal_official_long")


def corners(image):
    import cv2

    points, cells = [], []
    for i, (y, end_y) in enumerate(zip(YGRID, YGRID[1:])):
        for j, (x, end_x) in enumerate(zip(XGRID, XGRID[1:])):
            roi = image[y:end_y, x:end_x]
            features = cv2.goodFeaturesToTrack(
                roi, maxCorners=6, qualityLevel=0.01, minDistance=5
            )
            if features is not None:
                points.extend(features[:, 0] + [x, y])
                cells.extend([i * COLS + j] * len(features))
    return np.array(points, np.float32).reshape(-1, 1, 2), np.array(cells, int)


def tracks(first, second):
    import cv2

    start, cells = corners(first)
    if not len(start):
        return start[:, 0], start[:, 0], cells
    params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    end, found, _ = cv2.calcOpticalFlowPyrLK(first, second, start, None, **params)
    back, returned, _ = cv2.calcOpticalFlowPyrLK(second, first, end, None, **params)
    start, end, back = start[:, 0], end[:, 0], back[:, 0]
    inside = (end >= 0).all(1) & (end < [WIDTH, HEIGHT]).all(1)
    good = (
        found[:, 0].astype(bool)
        & returned[:, 0].astype(bool)
        & inside
        & (np.linalg.norm(back - start, axis=1) <= 1)
    )
    return start[good], end[good], cells[good]


def estimate(first, second, *, with_transform=False):
    import cv2

    start, end, cells = tracks(first, second)
    parity = (cells // COLS + cells % COLS) % 2
    estimates, residuals, agreement, coverage = [], [], [], []
    center_shifts, log_scales = [], []
    for fold in (0, 1):
        training = parity == fold
        if len(np.unique(cells[training])) < 3 or len(np.unique(cells[~training])) < 3:
            break
        model, inliers = cv2.estimateAffinePartial2D(
            start[training],
            end[training],
            method=cv2.RANSAC,
            ransacReprojThreshold=2,
            maxIters=1000,
            confidence=0.99,
            refineIters=10,
        )
        if model is None or not np.isfinite(model).all():
            break
        inliers = inliers[:, 0].astype(bool)
        occupied = len(np.unique(cells[training][inliers]))
        if occupied < 3:
            break

        def warp(x):
            return x @ model[:, :2].T + model[:, 2]

        if with_transform:
            center = np.array([(WIDTH - 1) / 2, (HEIGHT - 1) / 2])
            center_shifts.append(2 * (warp(center) - center))
            scale = np.hypot(model[0, 0], model[1, 0])
            log_scales.append(np.log(scale) if scale > 0 else np.nan)
        # Return all distances in pixels on the original 832×480 image.
        estimates.append(2 * np.median(np.linalg.norm(warp(GRID) - GRID, axis=1)))
        residuals.extend(
            2 * np.linalg.norm(end[~training] - warp(start[~training]), axis=1)
        )
        agreement.append(inliers.mean())
        coverage.append(occupied)
    row = dict(tracks=len(start), valid=int(len(estimates) == 2))
    row.update(
        grid_px="",
        local_p90_px="",
        track_p90_px="",
        inlier_fraction="",
        min_fit_cells="",
    )
    if row["valid"]:
        row.update(
            grid_px=np.mean(estimates),
            local_p90_px=np.quantile(residuals, 0.9),
            track_p90_px=2 * np.quantile(np.linalg.norm(end - start, axis=1), 0.9),
            inlier_fraction=np.mean(agreement),
            min_fit_cells=min(coverage),
        )
    if with_transform:
        row.update(center_dx_px="", center_dy_px="", log_scale="")
        if row["valid"] and np.isfinite(log_scales).all():
            dx, dy = np.mean(center_shifts, axis=0)
            row.update(center_dx_px=dx, center_dy_px=dy, log_scale=np.mean(log_scales))
    return row


def filename(method, pid, seed):
    if method == "causal_official_long":
        return PROJECT / "official-long/output/videos" / f"{seed}.mp4"
    folder = "segment-diagnostic" if seed < 30000 else "quota-study/replicate"
    return PROJECT / folder / "output/videos" / f"{pid:03d}-attention.mp4"


def score_video(
    method, pid, seed, *, source=None, start_frame=320, with_transform=False
):
    import cv2

    source = filename(method, pid, seed) if source is None else source
    if start_frame not in (0, 160, 320):
        raise ValueError("Expected one of the three original ten-second windows")
    cap = cv2.VideoCapture(str(source))
    try:
        if (
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != 489
            or cap.get(cv2.CAP_PROP_FPS) != 16
            or (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            != (832, 480)
        ):
            raise ValueError(f"Unexpected video properties: {source}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != start_frame:
            raise ValueError(f"Unable to seek to frame {start_frame}: {source}")
        rows = []
        previous = None
        for frame in range(start_frame, start_frame + 160):
            if not cap.grab():
                raise ValueError(f"Missing frame {frame} in {source}")
            if frame % 2:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError(f"Failed to decode frame {frame} in {source}")
            current = cv2.cvtColor(
                cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )
            if previous is not None:
                cv2.setRNGSeed(20261130 + frame)
                rows.append(
                    dict(
                        id=pid,
                        seed=seed,
                        method=method,
                        from_frame=frame - 2,
                        to_frame=frame,
                        **estimate(previous, current, with_transform=with_transform),
                    )
                )
            previous = current
        return rows
    finally:
        cap.release()


def extract(prompts):
    import cv2

    cv2.setNumThreads(1)
    pairs = []
    for p in prompts:
        for offset in (24000, 34000):
            seed = offset + p["id"]
            by_method = {
                method: score_video(method, p["id"], seed) for method in METHODS
            }
            left, right = (by_method[m] for m in METHODS)
            both = {
                a["from_frame"]
                for a, b in zip(left, right)
                if a["valid"] and b["valid"]
            }
            if not both:
                raise ValueError(f"No matched time points for {seed}")
            for method, rows in by_method.items():
                for row in rows:
                    row["matched"] = int(row["from_frame"] in both)
                pairs.extend(rows)
            print(f"{seed}  {len(both)}/79 matched pairs", flush=True)
    save("motion-pairs.csv", pairs)


def summarize(prompts):
    with (OUT / "motion-pairs.csv").open(encoding="utf-8") as stream:
        pairs = list(csv.DictReader(stream))
    clips = []
    stronger = []
    for p in prompts:
        for offset in (24000, 34000):
            pid = p["id"]
            seed = offset + pid
            quality = {}
            for method in METHODS:
                rows = [
                    r for r in pairs if int(r["seed"]) == seed and r["method"] == method
                ]
                if [int(r["from_frame"]) for r in rows] != list(range(320, 478, 2)):
                    raise ValueError(f"Incomplete optical tracks {seed=} {method=}")
                rows_ok = {
                    int(r["from_frame"])
                    for r in rows
                    if r["valid"] == "1"
                    and float(r["inlier_fraction"]) >= 0.5
                    and int(r["min_fit_cells"]) >= 6
                }
                quality[method] = rows_ok
            strict_frames = set.intersection(*quality.values())
            for method in METHODS:
                rows = [
                    r for r in pairs if int(r["seed"]) == seed and r["method"] == method
                ]
                video = filename(method, pid, seed)
                score = json.loads(
                    (
                        video.parent.parent / "scores/motion" / (video.stem + ".json")
                    ).read_text()
                )
                flow = score["flow_top5_px"][2]
                if len(flow) != len(rows) or (score["id"], score["method"]) != (
                    pid,
                    method,
                ):
                    raise ValueError(f"Cannot align archived flow to {video}")
                common = [r for r in rows if r["matched"] == "1"]
                restricted = [r for r in rows if int(r["from_frame"]) in strict_frames]
                for pool, stats_out in [(common, clips), (restricted, stronger)]:
                    stats = {}
                    for k in (
                        "grid_px",
                        "local_p90_px",
                        "track_p90_px",
                        "inlier_fraction",
                        "tracks",
                        "min_fit_cells",
                    ):
                        stats[k] = (
                            np.mean([float(r[k]) for r in pool]) if pool else np.nan
                        )
                    matched_flow = [
                        flow[(int(r["from_frame"]) - 320) // 2] for r in pool
                    ]
                    stats_out.append(
                        dict(
                            id=pid,
                            label=p["label"],
                            seed=seed,
                            method=method,
                            n=len(rows),
                            valid=sum(r["valid"] == "1" for r in rows),
                            matched=len(pool),
                            raft_px=np.mean(flow),
                            raft_matched_px=np.mean(matched_flow) if pool else np.nan,
                            **stats,
                        )
                    )
    save("motion-by-video.csv", clips)
    save("motion-strict-by-video.csv", stronger)
    ids = [p["id"] for p in prompts]
    comparisons = []
    strict_ids = [
        pid for pid in ids if all(r["matched"] for r in stronger if r["id"] == pid)
    ]
    for level, runs, included in [
        ("matched", clips, ids),
        ("matched_on_strict_prompts", clips, strict_ids),
        ("stricter", stronger, strict_ids),
    ]:
        if not included:
            continue
        indices = np.random.default_rng(20261130).integers(
            0, len(included), (20000, len(included))
        )
        for k in (
            "raft_px",
            "raft_matched_px",
            "grid_px",
            "local_p90_px",
            "track_p90_px",
            "inlier_fraction",
        ):
            means = np.array(
                [
                    [
                        np.mean(
                            [
                                r[k]
                                for r in runs
                                if r["id"] == pid and r["method"] == method
                            ]
                        )
                        for method in METHODS
                    ]
                    for pid in included
                ]
            )
            delta = means[:, 0] - means[:, 1]
            low, high = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
            used_pairs = sum(
                r["matched"]
                for r in runs
                if r["id"] in included and r["method"] == METHODS[0]
            )
            comparisons.append(
                dict(
                    coverage=level,
                    metric=k,
                    n_prompts=len(included),
                    matched_time_pairs=used_pairs,
                    deep_mean=means[:, 0].mean(),
                    official_mean=means[:, 1].mean(),
                    paired_mean=delta.mean(),
                    low=low,
                    high=high,
                    positive_prompts=int((delta > 0).sum()),
                )
            )
    save("motion-contrasts.csv", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summarize", action="store_true", help="Reuse the archived sparse tracks"
    )
    args = parser.parse_args()
    prompts = json.loads(
        (PROJECT / "segment-diagnostic/prompts.json").read_text(encoding="utf-8")
    )
    if not args.summarize:
        extract(prompts)
    summarize(prompts)
