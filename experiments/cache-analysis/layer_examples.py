"""Show fixed moments for the largest and smallest quality changes in two layer groups."""

import csv
import os

from PIL import Image, ImageDraw, ImageFont

from layer_robustness import NATIVE, STUDY, read_json
from motion_examples import images
from quota_effects import OUT, PROJECT


FRAMES = (8, 200, 328, 376, 424, 472)
TILE = (270, 156)


def panel(arm, example, name, font, bold):
    pid, seed = int(example["id"]), int(example["seed"])
    left, top, row_height = 190, 68, 190
    sheet = Image.new("RGB", (left + 6 * (TILE[0] + 3), top + 2 * row_height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (10, 8), f"{pid:03d}   {name}   |   seed {seed}", font=bold, fill="#23373e"
    )
    for column, frame in enumerate(FRAMES):
        draw.text(
            (left + column * (TILE[0] + 3), 39),
            f"{frame / 16:.1f} s",
            font=font,
            fill="#44575c",
        )
    for row_index, (method, base) in enumerate(
        ((NATIVE, PROJECT / "segment-diagnostic"), (arm, STUDY))
    ):
        folder = base / "output"
        stem = f"{pid:03d}-{method}"
        meta = read_json(folder / "meta" / f"{stem}.json")
        quality = read_json(folder / "scores/quality" / f"{stem}.json")
        if (meta["id"], meta["method"], meta["seed"]) != (pid, method, seed) or len(
            quality["musiq"]
        ) != 480:
            raise ValueError(f"Unmatched video or score for {stem}")
        y = top + row_height * row_index
        label = {
            "attention": "Deep Forcing",
            "starve_mid": "Halve layers 10-19",
            "starve_shallow": "Halve layers 0-9",
        }[method]
        draw.text((9, y + 9), label, font=bold, fill="#23373e")
        draw.text((9, y + 49), "MUSIQ, 20-30 s", font=font, fill="#44575c")
        draw.text(
            (9, y + 77),
            f"{quality['segments'][2]['musiq']:.2f}",
            font=bold,
            fill="#23373e",
        )
        video = folder / "videos" / f"{stem}.mp4"
        for column, (frame, image) in enumerate(
            zip(FRAMES, images(video, FRAMES, TILE))
        ):
            x = left + column * (TILE[0] + 3)
            sheet.paste(image, (x, y))
            draw.text(
                (x, y + TILE[1] + 1),
                f"MUSIQ {quality['musiq'][frame]:.1f}",
                font=font,
                fill="#44575c",
            )
    sheet.save(OUT / f"layers-{pid:03d}.jpg", quality=94)


def main():
    with (STUDY / "output/per-prompt-tail.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = [r for r in csv.DictReader(stream) if r["sample"] == "seed1"]
    prompts = {
        r["id"]: r["label"]
        for r in read_json(PROJECT / "segment-diagnostic/prompts.json")
    }
    font = ImageFont.truetype(
        "segoeui.ttf" if os.name == "nt" else "DejaVuSans.ttf", 17
    )
    bold = ImageFont.truetype(
        "segoeuib.ttf" if os.name == "nt" else "DejaVuSans-Bold.ttf", 18
    )
    for arm in ("starve_shallow", "starve_mid"):
        ordered = sorted(
            (r for r in rows if r["method"] == arm), key=lambda r: float(r["musiq"])
        )
        for r in (ordered[0], ordered[-1]):
            panel(arm, r, prompts[int(r["id"])], font, bold)


if __name__ == "__main__":
    main()
