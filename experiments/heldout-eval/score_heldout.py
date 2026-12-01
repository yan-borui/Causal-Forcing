"""Apply the archived DINO, MUSIQ and RAFT functions to all 80 held-out videos."""

import json
import sys
import time
from pathlib import Path

import cv2
import torch
from evaluate_segments import model_for, score_images, score_motion


BASE = Path(__file__).resolve().parent
BRANCHES = {
    "attention": "deep",
    "capped": "deep",
    "causal_sliding": "sliding",
    "causal_official_long": "official",
}


@torch.inference_mode()
def main():
    (metric,) = sys.argv[1:]
    if metric not in ("subject", "quality", "motion"):
        raise ValueError(metric)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    model = model_for(metric)
    rows = json.loads((BASE / "prompts_heldout.json").read_text())
    folder = BASE / "output/scores" / metric
    folder.mkdir(parents=True, exist_ok=True)
    for row in rows:
        pid, seed = row["id"], row["seed"]
        for method, branch in BRANCHES.items():
            stem = f"{pid:03d}-{method}" if branch == "deep" else str(seed)
            source = BASE / branch / "output"
            meta = json.loads((source / "meta" / f"{stem}.json").read_text())
            if (meta["id"], meta["seed"], meta["method"]) != (pid, seed, method):
                raise ValueError(f"Unexpected video metadata for {pid} {method}")
            filename = folder / f"{pid:03d}-{method}.json"
            if filename.exists():
                saved = json.loads(filename.read_text())
                if (
                    saved["id"],
                    saved["seed"],
                    saved["method"],
                    len(saved["segments"]),
                ) != (pid, seed, method, 3):
                    raise ValueError(f"Conflicting score at {filename}")
                continue
            video = source / "videos" / f"{stem}.mp4"
            start = time.monotonic()
            scores = (
                score_motion(model, video)
                if metric == "motion"
                else score_images(metric, model, video)
            )
            scores.update(
                id=pid, seed=seed, method=method, seconds=time.monotonic() - start
            )
            temp = filename.with_suffix(".partial")
            temp.write_text(json.dumps(scores, allow_nan=False))
            temp.replace(filename)
            print(metric, pid, method, round(scores["seconds"], 2), flush=True)


if __name__ == "__main__":
    main()
