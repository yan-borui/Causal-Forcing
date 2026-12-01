"""Display the fixed observation times with a separate method permutation per prompt."""

import argparse
import csv
import os
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from summarize import ARMS, BASE, itemfile, read

sys.path.insert(0, str(BASE.parent / "cache-analysis"))


FRAMES = (0, 320, 352, 384, 416, 448, 479)
TARGETS = HERE / "targets.csv"
PANELS = HERE / "panels"


def table(filename):
    with filename.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(filename, rows):
    with filename.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assignments(p):
    arms = list(ARMS)
    random.Random(2026120100 + p["source_line"]).shuffle(arms)
    return dict(zip("ABCD", arms))


def sheet(p, target, code=None):
    from PIL import Image, ImageDraw, ImageFont
    from motion_examples import images

    mapping = assignments(p)
    font = ImageFont.truetype(
        "msyh.ttc" if os.name == "nt" else "NotoSansCJK-Regular.ttc", 19
    )
    if code:
        cols = 2
        page = Image.new("RGB", (2 * 834, 4 * 512), "white")
        draw = ImageDraw.Draw(page)
        for j, pic in enumerate(
            images(itemfile(p, mapping[code], "videos"), FRAMES, (832, 480))
        ):
            x, y = (j % cols) * 834, (j // cols) * 512
            draw.text(
                (x + 4, y + 2),
                f"M{p['source_line']:03d} {target}  {code}   {FRAMES[j] / 16:g} s",
                font=font,
                fill="#273940",
            )
            page.paste(pic, (x, y + 31))
        page.save(PANELS / f"M{p['source_line']:03d}-{code}-full.jpg", quality=97)
        return
    tile = (271, 156)
    left, top = 48, 70
    page = Image.new(
        "RGB", (left + len(FRAMES) * (tile[0] + 3), top + 4 * (tile[1] + 3)), "white"
    )
    draw = ImageDraw.Draw(page)
    draw.text(
        (4, 3),
        f"M{p['source_line']:03d}   判读目标   {target}",
        font=font,
        fill="#243840",
    )
    for j, frame in enumerate(FRAMES):
        draw.text(
            (left + j * (tile[0] + 3), 38),
            f"{frame / 16:.2f} s",
            font=font,
            fill="#384f58",
        )
    for i, (letter, arm) in enumerate(mapping.items()):
        meta = read(itemfile(p, arm, "meta"))
        if (meta["id"], meta["seed"], meta["method"], meta["frames"]) != (
            p["id"],
            p["seed"],
            arm,
            489,
        ):
            raise ValueError("Video identity mismatch")
        y = top + i * (tile[1] + 3)
        draw.text((13, y + 55), letter, font=font, fill="#23383f")
        for j, thumb in enumerate(images(itemfile(p, arm, "videos"), FRAMES, tile)):
            page.paste(thumb, (left + j * (tile[0] + 3), y))
    page.save(PANELS / f"M{p['source_line']:03d}.jpg", quality=96)


def main(detail):
    import cv2

    cv2.setNumThreads(1)
    PANELS.mkdir(exist_ok=True)
    prompts = read(BASE / "prompts_heldout.json")
    targets = {int(r["source_line"]): r["target"] for r in table(TARGETS)}
    if set(targets) != {p["source_line"] for p in prompts}:
        raise ValueError("Targets differ from the frozen prompts")
    if detail:
        line, code = detail
        (p,) = [p for p in prompts if p["source_line"] == int(line)]
        if code not in ("A", "B", "C", "D"):
            raise ValueError("Expected an anonymous row A–D")
        sheet(p, targets[int(line)], code)
        return
    key = []
    for p in prompts:
        sheet(p, targets[p["source_line"]])
        key.extend(
            dict(
                id=p["id"],
                source_line=p["source_line"],
                seed=p["seed"],
                code=code,
                method=arm,
            )
            for code, arm in assignments(p).items()
        )
    write_table(HERE / "key.csv", key)
    print(
        f"Wrote {len(prompts)} anonymous panels, each with four videos at seven times."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail", nargs=2, metavar=("SOURCE_LINE", "ROW"))
    main(parser.parse_args().detail)
