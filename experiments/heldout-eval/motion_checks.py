"""Check the held-out motion gap and prespecified camera directions on existing MP4s."""

import argparse
from collections import defaultdict
import csv
import sys

import numpy as np

from summarize import ARMS, BASE, OUT, itemfile, read, save

sys.path.insert(0, str(BASE.parent / "cache-analysis"))
from image_motion import score_video


NATIVE_OFFICIAL = ("attention", "causal_official_long")
# Source-line numbers from the sampling manifest, with sign in image coordinates.
CAMERA = {
    78: ("zoom_in", "log_scale", 8),
    838: ("zoom_out", "log_scale", -8),
    842: ("pull_out", "log_scale", -8),
    252: ("pan_right", "center_dx_px", -8),
    248: ("static", "grid_px", 1),
}


def track(prompts):
    import cv2

    cv2.setNumThreads(1)
    records = []
    for p in prompts:
        explicit = p["source_line"] in CAMERA
        for method in ARMS if explicit else NATIVE_OFFICIAL:
            for start in (0, 160, 320) if explicit else (320,):
                pairs = score_video(
                    method,
                    p["id"],
                    p["seed"],
                    source=itemfile(p, method, "videos"),
                    start_frame=start,
                    with_transform=True,
                )
                if [r["from_frame"] for r in pairs] != list(
                    range(start, start + 158, 2)
                ):
                    raise ValueError(f"Unmatched tracks in {p['id']} {method}")
                for r in pairs:
                    records.append(dict(start=start // 16, **r))
        print(f"tracked M{p['source_line']:03d}", flush=True)
    save("tracking-pairs.csv", records)


def quality(r):
    return (
        r["valid"] == "1"
        and float(r["inlier_fraction"]) >= 0.5
        and int(r["min_fit_cells"]) >= 6
    )


def motion_gap(
    prompts,
    pairs,
    methods=NATIVE_OFFICIAL,
    columns=("deep", "official"),
    prefix="motion",
):
    videos, statistics = [], []
    for p in prompts:
        pid = p["id"]
        arms = {m: pairs[pid, m, 20] for m in methods}
        flows = {}
        for method in methods:
            score = read(OUT / f"scores/motion/{pid:03d}-{method}.json")
            flow = np.asarray(score["flow_top5_px"][2], dtype=float)
            if (
                (score["id"], score["seed"], score["method"])
                != (pid, p["seed"], method)
                or flow.shape != (79,)
                or not np.isfinite(flow).all()
            ):
                raise ValueError(f"Cannot align RAFT scores for {pid} {method}")
            flows[method] = flow
        for level in ("matched", "stricter"):
            usable = [
                {
                    i
                    for i, r in records.items()
                    if (quality(r) if level == "stricter" else r["valid"] == "1")
                }
                for records in arms.values()
            ]
            common = sorted(set.intersection(*usable))
            for method, records in arms.items():
                flow = flows[method]
                eligible = [records[i] for i in common]
                values = {
                    k: np.mean([float(r[k]) for r in eligible]) if common else ""
                    for k in ("grid_px", "local_p90_px", "track_p90_px")
                }
                videos.append(
                    dict(
                        id=pid,
                        seed=p["seed"],
                        method=method,
                        level=level,
                        matched=len(common),
                        valid=sum(r["valid"] == "1" for r in records.values()),
                        raft_full=np.mean(flow),
                        raft_matched=np.mean([flow[(i - 320) // 2] for i in common])
                        if common
                        else "",
                        **values,
                    )
                )
    save(f"{prefix}-by-video.csv", videos)
    for level in ("matched", "matched_on_strict_prompts", "stricter"):
        strict_ids = {
            r["id"] for r in videos if r["level"] == "stricter" and r["matched"]
        }
        pool = "matched" if level == "matched_on_strict_prompts" else level
        group = [
            r
            for r in videos
            if r["level"] == pool
            and r["matched"]
            and (level != "matched_on_strict_prompts" or r["id"] in strict_ids)
        ]
        ids = sorted({r["id"] for r in group})
        if not ids:
            continue
        by_id = {(r["id"], r["method"]): r for r in group}
        draws = np.random.default_rng(20261130).integers(0, len(ids), (20000, len(ids)))
        for metric in (
            "raft_full",
            "raft_matched",
            "grid_px",
            "local_p90_px",
            "track_p90_px",
        ):
            measures = np.array(
                [[by_id[i, arm][metric] for arm in methods] for i in ids]
            )
            differences = measures[:, 0] - measures[:, 1]
            lo, hi = np.quantile(differences[draws].mean(axis=1), [0.025, 0.975])
            statistics.append(
                dict(
                    level=level,
                    metric=metric,
                    n_prompts=len(ids),
                    paired_frames=sum(by_id[i, methods[0]]["matched"] for i in ids),
                    **{
                        columns[0]: measures[:, 0].mean(),
                        columns[1]: measures[:, 1].mean(),
                    },
                    delta=differences.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    positive=int((differences > 0).sum()),
                )
            )
    save(f"{prefix}-contrasts.csv", statistics)
    return videos


def add_tracks(lookup, filename):
    with filename.open(encoding="utf-8-sig", newline="") as file:
        for r in csv.DictReader(file):
            group = lookup[int(r["id"]), r["method"], int(r["start"])]
            frame = int(r["from_frame"])
            if frame in group:
                raise ValueError(
                    f"Repeated time pair in {filename.name}: {r['id']} {r['method']} {frame}"
                )
            group[frame] = r


def camera_direction(prompts, pairs):
    records = []
    for p in prompts:
        if p["source_line"] not in CAMERA:
            continue
        pid = p["id"]
        target, feature, factor = CAMERA[p["source_line"]]
        for start in (0, 10, 20):
            by_arm = {arm: pairs[pid, arm, start] for arm in ARMS}
            masks = {
                arm: {i for i, r in data.items() if quality(r) and r[feature] != ""}
                for arm, data in by_arm.items()
            }
            for pool_name in ("common_four", "each_method"):
                for arm, data in by_arm.items():
                    included = sorted(
                        set.intersection(*masks.values())
                        if pool_name == "common_four"
                        else masks[arm]
                    )
                    values = np.array(
                        [factor * float(data[i][feature]) for i in included]
                    )
                    records.append(
                        dict(
                            id=pid,
                            source_line=p["source_line"],
                            seed=p["seed"],
                            method=arm,
                            target=target,
                            feature=feature,
                            start=start,
                            pool=pool_name,
                            n=len(values),
                            total_pairs=79,
                            mean=values.mean() if len(values) else "",
                            median=np.median(values) if len(values) else "",
                            fraction_in_direction=np.mean(values > 0)
                            if len(values) and target != "static"
                            else "",
                        )
                    )
    save("camera-direction.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse-tracks", action="store_true")
    mode.add_argument("--tracks-only", action="store_true")
    options = parser.parse_args()
    prompts = read(BASE / "prompts_heldout.json")
    if not options.reuse_tracks:
        track(prompts)
    if options.tracks_only:
        sys.exit(0)
    lookup = defaultdict(dict)
    add_tracks(lookup, OUT / "tracking-pairs.csv")
    for p in prompts:
        explicit = p["source_line"] in CAMERA
        for arm in ARMS if explicit else NATIVE_OFFICIAL:
            for start in (0, 10, 20) if explicit else (20,):
                if set(lookup[p["id"], arm, start]) != set(
                    range(16 * start, 16 * start + 158, 2)
                ):
                    raise ValueError(f"Incomplete archived tracks for {p['id']} {arm}")
    motion_gap(prompts, lookup)
    camera_direction(prompts, lookup)
