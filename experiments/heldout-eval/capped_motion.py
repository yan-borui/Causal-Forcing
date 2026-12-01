"""Post-hoc comparison of capped and native motion on the 20 independent prompts."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from motion_checks import add_tracks, motion_gap, score_video
from summarize import BASE, OUT, itemfile, read, save


METHODS = ("capped", "attention")
FRAMES = range(320, 478, 2)
SUPPLEMENT = OUT / "capped-tracking-pairs.csv"


def extract_missing(prompts):
    import cv2

    cv2.setNumThreads(1)
    print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}, CPU tracking", flush=True)
    with TemporaryDirectory(dir=OUT) as scratch:
        staged = Path(scratch) / SUPPLEMENT.name
        with staged.open("w", newline="", encoding="utf-8") as stream:
            writer = None
            for p in prompts:
                pid, seed = p["id"], p["seed"]
                meta = read(itemfile(p, "capped", "meta"))
                if (meta["id"], meta["seed"], meta["method"], meta["frames"]) != (
                    pid,
                    seed,
                    "capped",
                    489,
                ):
                    raise ValueError(f"Unexpected source identity for {pid}")
                pairs = score_video(
                    "capped",
                    pid,
                    seed,
                    source=itemfile(p, "capped", "videos"),
                    start_frame=320,
                    with_transform=True,
                )
                if [r["from_frame"] for r in pairs] != list(FRAMES):
                    raise ValueError(f"Missing video frame pairs for {pid}")
                records = [dict(start=20, **r) for r in pairs]
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                    writer.writeheader()
                writer.writerows(records)
                print(
                    f"M{p['source_line']:03d}: {len(pairs)} late frame pairs",
                    flush=True,
                )
        staged.replace(SUPPLEMENT)


def support_contributions(prompts, videos):
    """Weight each common or excluded time point by 1/79, including prompts with no strict fit."""
    results = []
    for level in ("matched", "stricter"):
        lookup = {(r["id"], r["method"]): r for r in videos if r["level"] == level}
        deltas, sizes = [], []
        for p in prompts:
            cap, native = (lookup[p["id"], method] for method in METHODS)
            count = cap["matched"]
            full = cap["raft_full"] - native["raft_full"]
            common = (
                (cap["raft_matched"] - native["raft_matched"]) * count / len(FRAMES)
                if count
                else 0.0
            )
            deltas.append((full, common, full - common))
            sizes.append(count)
        values = np.asarray(deltas)
        draws = np.random.default_rng(20261130).integers(
            0, len(prompts), (20000, len(prompts))
        )
        low, high = np.quantile(values[draws].mean(axis=1), [0.025, 0.975], axis=0)
        for j, term in enumerate(
            ("full", "common_contribution", "excluded_contribution")
        ):
            results.append(
                dict(
                    level=level,
                    term=term,
                    n_prompts=len(prompts),
                    prompts_with_fit=np.count_nonzero(sizes),
                    common_frames=sum(sizes),
                    total_frames=len(prompts) * len(FRAMES),
                    delta=values[:, j].mean(),
                    ci_low=low[j],
                    ci_high=high[j],
                )
            )
    save("capped-motion-support.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract-missing",
        action="store_true",
        help="Fill the absent capped tracks from the archived MP4s",
    )
    args = parser.parse_args()
    prompts = read(BASE / "prompts_heldout.json")
    if len(prompts) != 20 or len({p["id"] for p in prompts}) != 20:
        raise ValueError("Expected the complete frozen held-out manifest")
    lookup = defaultdict(dict)
    add_tracks(lookup, OUT / "tracking-pairs.csv")
    missing = [p for p in prompts if (p["id"], "capped", 20) not in lookup]
    if missing:
        if not SUPPLEMENT.exists():
            if not args.extract_missing:
                raise FileNotFoundError(
                    f"Expected {SUPPLEMENT.name}; use --extract-missing with the source MP4s"
                )
            extract_missing(missing)
        add_tracks(lookup, SUPPLEMENT)
    for p in prompts:
        for method in METHODS:
            data = lookup[p["id"], method, 20]
            if set(data) != set(FRAMES) or any(
                int(r["seed"]) != p["seed"] or int(r["to_frame"]) != t + 2
                for t, r in data.items()
            ):
                raise ValueError(
                    f"Incomplete or misaligned tracks for {p['id']} {method}"
                )
    videos = motion_gap(
        prompts,
        lookup,
        methods=METHODS,
        columns=("capped", "deep"),
        prefix="capped-motion",
    )
    support_contributions(prompts, videos)
    print(
        f"Compared {len(prompts)} paired prompts at {len(FRAMES)} original RAFT times each."
    )


if __name__ == "__main__":
    main()
