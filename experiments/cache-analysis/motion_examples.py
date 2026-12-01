"""Review both seeds of the four prompts with the largest mean late RAFT gap."""

import csv
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from image_motion import METHODS, filename
from quota_effects import OUT, PROJECT


FRAMES = (0, 80, 160, 240, 320, 400, 479)
TILES = (252, 145)


def images(video, frames=FRAMES, tile=TILES):
    cap = cv2.VideoCapture(str(video))
    try:
        for frame in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Missing frame {frame} in {video}")
            yield Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize(
                tile, Image.Resampling.LANCZOS
            )
    finally:
        cap.release()


def main(output=OUT, frames=FRAMES):
    rows = list(csv.DictReader((OUT / "motion-by-video.csv").open(encoding="utf-8")))
    ids = sorted({int(r["id"]) for r in rows})
    gaps = {}
    for pid in ids:
        means = [
            np.mean(
                [
                    float(r["raft_px"])
                    for r in rows
                    if int(r["id"]) == pid and r["method"] == arm
                ]
            )
            for arm in METHODS
        ]
        gaps[pid] = means[0] - means[1]
    with (PROJECT / "sliding-baseline/output/paired-segments.csv").open(
        encoding="utf-8"
    ) as stream:
        scored = {
            (int(r["seed"]), r["method"], int(r["start"])): r
            for r in csv.DictReader(stream)
        }
    font = ImageFont.truetype(
        "segoeui.ttf" if os.name == "nt" else "DejaVuSans.ttf", 17
    )
    bold = ImageFont.truetype(
        "segoeuib.ttf" if os.name == "nt" else "DejaVuSans-Bold.ttf", 19
    )
    for pid in sorted(ids, key=gaps.get, reverse=True)[:4]:
        selected = [r for r in rows if int(r["id"]) == pid]
        left = 223
        page = Image.new(
            "RGB",
            (left + len(frames) * (TILES[0] + 2) + 8, 70 + 4 * (TILES[1] + 8) + 15),
            "white",
        )
        draw = ImageDraw.Draw(page)
        draw.text(
            (12, 5), f"{pid:03d}   {selected[0]['label']}", font=bold, fill="#172c36"
        )
        for i, frame in enumerate(frames):
            draw.text(
                (left + i * (TILES[0] + 2), 39),
                f"{frame / 16:.2f} s",
                font=font,
                fill="#374d56",
            )
        for i, r in enumerate(selected):
            seed = int(r["seed"])
            method = r["method"]
            y = 70 + i * (TILES[1] + 8)
            mark = "#006777" if method == "attention" else "#884827"
            draw.text(
                (12, y + 4),
                "Deep Forcing" if method == "attention" else "Official long",
                font=bold,
                fill=mark,
            )
            draw.text((12, y + 28), f"Seed {seed}", font=font, fill="#172c36")
            for x, title in zip((12, 85, 151), ("Time (s)", "RAFT px", "MUSIQ")):
                draw.text((x, y + 56), title, font=font, fill="#445962")
            for index, start in enumerate((0, 10, 20)):
                scores = scored[seed, method, start]
                cells = (
                    f"{start}–{start + 10}",
                    f"{float(scores['flow_top5_px']):.1f}",
                    f"{float(scores['musiq']):.1f}",
                )
                for x, value in zip((12, 85, 151), cells):
                    draw.text(
                        (x, y + 78 + 20 * index), value, font=font, fill="#172c36"
                    )
            for j, img in enumerate(images(filename(method, pid, seed), frames)):
                page.paste(img, (left + j * (TILES[0] + 2), y))
        page.save(output / f"motion-{pid:03d}.jpg", quality=93)


if __name__ == "__main__":
    main()
