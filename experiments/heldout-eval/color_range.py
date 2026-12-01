"""Describe the RGB channel spread after saturated colors appeared in the camera examples."""

import cv2
import numpy as np

from summarize import ARMS, BASE, itemfile, read, save


def sample_video(video):
    capture = cv2.VideoCapture(str(video))
    values = []
    try:
        if (capture.get(cv2.CAP_PROP_FRAME_COUNT), capture.get(cv2.CAP_PROP_FPS)) != (
            489,
            16,
        ):
            raise ValueError(f"Unexpected frame count or rate: {video}")
        for frame in range(480):
            if not capture.grab():
                raise ValueError(f"Missing frame {frame} in {video}")
            if frame % 8:
                continue
            ok, bgr = capture.retrieve()
            if not ok or bgr.shape != (480, 832, 3):
                raise ValueError(f"Unreadable frame {frame} in {video}")
            spread = np.maximum(
                np.maximum(bgr[:, :, 0], bgr[:, :, 1]), bgr[:, :, 2]
            ) - np.minimum(np.minimum(bgr[:, :, 0], bgr[:, :, 1]), bgr[:, :, 2])
            values.append((spread.mean() / 255, 100 * (spread >= 250).mean()))
    finally:
        capture.release()
    return np.asarray(values).reshape(3, 20, 2).mean(axis=1)


def main():
    cv2.setNumThreads(1)
    prompts = read(BASE / "prompts_heldout.json")
    fields = ("mean_channel_range", "near_full_range_pct")
    rows, contrasts = [], []
    for p in prompts:
        for arm in ARMS:
            windows = sample_video(itemfile(p, arm, "videos"))
            for i, (spread, extreme) in enumerate(windows):
                rows.append(
                    dict(
                        id=p["id"],
                        seed=p["seed"],
                        method=arm,
                        start=i * 10,
                        sampled_frames=20,
                        mean_channel_range=spread,
                        near_full_range_pct=extreme,
                    )
                )
        print(f"color M{p['source_line']:03d}", flush=True)
    save("per-video-color.csv", rows)
    by_key = {(r["id"], r["method"], r["start"]): r for r in rows}
    draws = np.random.default_rng(20261130).integers(
        0, len(prompts), (20000, len(prompts))
    )
    for metric in fields:
        for arm in ARMS:
            windows = np.array(
                [
                    [by_key[p["id"], arm, start][metric] for start in (0, 20)]
                    for p in prompts
                ]
            )
            sliding = np.array(
                [
                    [
                        by_key[p["id"], "causal_sliding", start][metric]
                        for start in (0, 20)
                    ]
                    for p in prompts
                ]
            )
            change = windows[:, 1] - windows[:, 0]
            extra = (sliding[:, 1] - sliding[:, 0]) - change
            lo, hi = np.quantile(extra[draws].mean(axis=1), [0.025, 0.975])
            contrasts.append(
                dict(
                    method=arm,
                    metric=metric,
                    n=len(prompts),
                    early=windows[:, 0].mean(),
                    late=windows[:, 1].mean(),
                    late_minus_early=change.mean(),
                    sliding_minus_method_drift=extra.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    positive=int((extra > 0).sum()),
                )
            )
    save("color-drift.csv", contrasts)


if __name__ == "__main__":
    main()
