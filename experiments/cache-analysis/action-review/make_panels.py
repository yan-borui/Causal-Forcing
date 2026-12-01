"""Render shuffled, anonymously labelled late-frame panels from existing videos."""

import csv
import json
import os
import random
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prefix_drift import METHODS, PROJECT, source

FRAMES = (320, 344, 368, 392, 416, 440, 479)
TILE = (236, 136)
LEFT, TOP, GAP = 60, 48, 3


def frames_for(pid, seed, method, indices=FRAMES, tile=TILE):
    folder, stem = source(method, pid, seed)
    meta = json.loads((folder / "meta" / f"{stem}.json").read_text(encoding="utf-8"))
    if (meta["seed"], meta["id"], meta["method"]) != (seed, pid, method):
        raise ValueError(f"Source identity mismatch for {pid} {method}")
    cap = cv2.VideoCapture(str(folder / "videos" / f"{stem}.mp4"))
    try:
        if (cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)) != (489, 16):
            raise ValueError(f"Unexpected length or frame rate for {seed} {method}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, indices[0])
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != indices[0]:
            raise ValueError(f"Seek failed for {seed} {method}")
        chosen = set(indices)
        for frame in range(indices[0], indices[-1] + 1):
            if not cap.grab():
                raise ValueError(f"Cannot decode {seed} {method} at frame {frame}")
            if frame in chosen:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise ValueError(
                        f"Cannot retrieve {seed} {method} at frame {frame}"
                    )
                thumb = cv2.resize(bgr, tile, interpolation=cv2.INTER_AREA)
                yield Image.fromarray(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def main():
    cv2.setNumThreads(1)
    prompts = json.loads(
        (PROJECT / "segment-diagnostic/prompts.json").read_text(encoding="utf-8")
    )
    out = HERE / "panels"
    out.mkdir(exist_ok=True)
    font = ImageFont.truetype(
        "segoeui.ttf" if os.name == "nt" else "DejaVuSans.ttf", 18
    )
    key = []
    for prompt in prompts:
        pid = prompt["id"]
        clips = [(base + pid, method) for base in (24000, 34000) for method in METHODS]
        random.Random(26113000 + pid).shuffle(clips)
        for page in range(2):
            image = Image.new(
                "RGB", (LEFT + 7 * (TILE[0] + GAP), TOP + 5 * (TILE[1] + GAP)), "white"
            )
            draw = ImageDraw.Draw(image)
            draw.text((5, 11), f"{pid:03d}", font=font, fill="#263641")
            for col, frame in enumerate(FRAMES):
                draw.text(
                    (LEFT + col * (TILE[0] + GAP), 11),
                    f"{frame / 16:.2f} s",
                    font=font,
                    fill="#34484f",
                )
            for row, (seed, method) in enumerate(clips[5 * page : 5 * page + 5]):
                code = chr(ord("A") + 5 * page + row)
                key.append(dict(id=pid, code=code, seed=seed, method=method))
                y = TOP + row * (TILE[1] + GAP)
                draw.text((18, y + 51), code, font=font, fill="#263641")
                for col, thumb in enumerate(frames_for(pid, seed, method)):
                    image.paste(thumb, (LEFT + col * (TILE[0] + GAP), y))
            image.save(out / f"{pid:03d}-{page + 1}.jpg", quality=91)
        print(f"{pid:03d}  10 anonymous sequences", flush=True)
    with (HERE / "key.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("id", "code", "seed", "method"))
        writer.writeheader()
        writer.writerows(key)


if __name__ == "__main__":
    main()
