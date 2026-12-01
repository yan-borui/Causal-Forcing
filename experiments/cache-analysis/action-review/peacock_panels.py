"""Review every half-second of the ten peacock clips, retaining the original clip codes."""

import csv
import os
import argparse

import cv2
from PIL import Image, ImageDraw, ImageFont

from make_panels import HERE, frames_for


INDICES = tuple(range(0, 480, 8)) + (479,)
TILE = (190, 110)
COLS = 9


def main(enlarge=False):
    with (HERE / "key.csv").open(encoding="utf-8") as stream:
        clips = [r for r in csv.DictReader(stream) if r["id"] == "86"]
    if len(clips) != 10 or len({r["code"] for r in clips}) != 10:
        raise ValueError("Incomplete peacock panel")
    cv2.setNumThreads(1)
    out = HERE / "peacock"
    out.mkdir(exist_ok=True)
    font = ImageFont.truetype(
        "segoeui.ttf" if os.name == "nt" else "DejaVuSans.ttf", 15
    )
    if enlarge:
        by_code = {r["code"]: r for r in clips}
        # Side-on spreads, broad wings and partially hidden feathers in the regular panels.
        selections = [
            ("I", [5, 6, 7, 8, 9, 11, 13, 15, 17]),
            ("A", [28, 29, 30]),
            ("C", [26, 27, 28]),
            ("D", [51, 54, 57]),
            ("E", [47, 48, 49]),
            ("F", [37, 38, 44]),
            ("G", [12, 13, 14]),
        ]
        for batch in range(3):
            group = (
                selections[:1]
                if batch == 0
                else selections[1 + 3 * (batch - 1) : 1 + 3 * batch]
            )
            sheet = Image.new("RGB", (3 * 416, 3 * 266), "white")
            index = 0
            for code, ticks in group:
                r = by_code[code]
                indices = [INDICES[i] for i in ticks]
                thumbs = frames_for(
                    86, int(r["seed"]), r["method"], indices=indices, tile=(416, 240)
                )
                for tick, frame, thumb in zip(ticks, indices, thumbs):
                    y, x = divmod(index, 3)
                    draw = ImageDraw.Draw(sheet)
                    draw.text(
                        (x * 416 + 4, y * 266 + 3),
                        f"086 {code}    {tick:02d} / {frame / 16:.2f} s",
                        font=font,
                        fill="#34484f",
                    )
                    sheet.paste(thumb, (x * 416, y * 266 + 25))
                    index += 1
            sheet.save(out / f"feathers-{batch + 1}.jpg", quality=94)
        return
    for r in clips:
        sheet = Image.new(
            "RGB", (COLS * (TILE[0] + 2), 32 + 7 * (TILE[1] + 22)), "white"
        )
        draw = ImageDraw.Draw(sheet)
        draw.text(
            (5, 3),
            f"086 {r['code']}   |   observation / time",
            font=font,
            fill="#20353c",
        )
        images = frames_for(86, int(r["seed"]), r["method"], indices=INDICES, tile=TILE)
        for i, (frame, thumb) in enumerate(zip(INDICES, images)):
            y, x = divmod(i, COLS)
            x *= TILE[0] + 2
            y = 32 + y * (TILE[1] + 22)
            draw.text(
                (x + 2, y), f"{i:02d}  /  {frame / 16:.2f} s", font=font, fill="#34484f"
            )
            sheet.paste(thumb, (x, y + 20))
        sheet.save(out / f"086-{r['code']}.jpg", quality=91)
    print(f"{len(clips)} clips, {len(INDICES)} sampled frames each")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--enlarge",
        action="store_true",
        help="Inspect the candidate fan/wing frames at half resolution",
    )
    main(parser.parse_args().enlarge)
