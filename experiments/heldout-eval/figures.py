"""Render independent-test trends, paired differences and predeclared video examples."""

import csv
import os
import argparse
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from summarize import ARMS, BASE, OUT, itemfile, read


FIGS = OUT / "figures"
SERIES = {
    "causal_sliding": ("普通滑窗", "#aa602d", "s"),
    "attention": ("Deep Forcing", "#326a95", "^"),
    "capped": ("单帧限额", "#177366", "o"),
    "causal_official_long": ("官方长视频版", "#76638a", "D"),
}
SCALES = (
    ("subject_pct", "主体一致性（%）"),
    ("musiq", "MUSIQ（分）"),
    ("flow_px", "RAFT 位移（像素/采样帧对）"),
)


def table(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def decorate(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, colors="#475861")
    ax.set_axisbelow(True)


def trends(plt):
    summary = table("means.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8))
    fig.subplots_adjust(top=0.81, bottom=0.23, left=0.065, right=0.99, wspace=0.24)
    for ax, (key, title) in zip(axes, SCALES):
        for i, arm in enumerate(ARMS):
            rows = sorted(
                (r for r in summary if r["method"] == arm and r["metric"] == key),
                key=lambda r: int(r["start"]),
            )
            mean = np.array([float(r["mean"]) for r in rows])
            lower = [float(r["ci_low"]) for r in rows]
            upper = [float(r["ci_high"]) for r in rows]
            label, color, marker = SERIES[arm]
            x = np.arange(3) + (i - 1.5) * 0.055
            ax.vlines(x, lower, upper, color=color, alpha=0.45, linewidth=1.3)
            ax.plot(
                x,
                mean,
                marker=marker,
                label=label,
                markersize=5.8,
                linewidth=1.8,
                color=color,
            )
        ax.set_xticks(range(3), ("0–10 s", "10–20 s", "20–30 s"))
        ax.set_xlim(-0.27, 2.27)
        ax.set_title(title, loc="left", color="#263941", weight="bold", fontsize=12)
        ax.grid(axis="y", color="#dfe6e8", linewidth=0.68)
        decorate(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", frameon=False, ncol=4, fontsize=10)
    fig.savefig(FIGS / "segment-means.png", dpi=220, facecolor="white")
    plt.close(fig)


def differences(plt, prompts, labels):
    tail = [
        r
        for r in table("per-prompt-differences.csv")
        if r["start"] == "20" and r["method"] == "capped"
    ]
    summary = [
        r
        for r in table("paired-differences.csv")
        if r["start"] == "20" and r["method"] == "capped"
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 8.3), sharey=True)
    fig.subplots_adjust(left=0.169, right=0.987, bottom=0.102, top=0.92, wspace=0.16)
    n = len(prompts)
    for ax, (key, title) in zip(axes, SCALES):
        for reference, offset in (("causal_sliding", -0.15), ("attention", 0.15)):
            label, color, marker = SERIES[reference]
            by_id = {
                int(r["id"]): float(r[key]) for r in tail if r["reference"] == reference
            }
            vals = [by_id[p["id"]] for p in prompts]
            ax.scatter(
                vals,
                np.arange(n) + offset,
                color=color,
                marker=marker,
                s=24,
                label="限额减" + label,
            )
            (stat,) = [
                r for r in summary if r["reference"] == reference and r["metric"] == key
            ]
            y = n + 0.3 + offset
            ax.hlines(
                y,
                float(stat["ci_low"]),
                float(stat["ci_high"]),
                linewidth=2,
                color=color,
            )
            ax.scatter(
                float(stat["delta"]), y, color=color, s=37, marker=marker, zorder=3
            )
        ax.axvline(0, color="#65757c", linestyle="--", linewidth=0.9)
        ax.axhline(n - 0.45, color="#acbdc0", linewidth=0.8)
        ax.grid(axis="y", color="#edf0f0", linewidth=0.7)
        ax.set_title(
            title.replace("（%）", "（百分点）"), loc="left", weight="bold", fontsize=11
        )
        ax.set_ylim(n + 0.98, -0.82)
        decorate(ax)
    axes[0].set_yticks(
        [*range(n), n + 0.3],
        [f"M{p['source_line']:03d}  {labels[str(p['id'])]}" for p in prompts]
        + ["20 条均值"],
    )
    axes[0].tick_params(axis="y", labelsize=8.1)
    handles, text = axes[0].get_legend_handles_labels()
    fig.legend(handles, text, loc="lower center", frameon=False, ncol=2)
    fig.savefig(FIGS / "paired-tail.png", dpi=220, facecolor="white")
    plt.close(fig)


def picture_rows(
    prompt, label, methods, scores, filename, font, bold, *, motion_windows=False
):
    import cv2

    frames = (0, 80, 160, 240, 320, 400, 480)
    left = 225 if motion_windows else 184
    top, pitch = 71, 142
    width, height = 228, 132
    sheet = Image.new(
        "RGB",
        (left + len(frames) * (width + 3) + 3, top + len(methods) * pitch),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    header = f"M{prompt['source_line']:03d}  {label}    |    种子 {prompt['seed']}"
    if scores is not None and not motion_windows:
        header += "    |    图中分数取 20–30 秒"
    draw.text((9, 4), header, font=bold, fill="#203740")
    for col, frame in enumerate(frames):
        draw.text(
            (left + col * (width + 3), 41),
            f"{frame / 16:g} s",
            font=font,
            fill="#394e55",
        )
    for row, arm in enumerate(methods):
        y = top + row * pitch
        name, color, _ = SERIES[arm]
        draw.text((8, y + 6), name, font=bold, fill=color)
        if motion_windows:
            for x, title in ((8, "秒"), (81, "RAFT px"), (156, "MUSIQ")):
                draw.text((x, y + 34), title, font=font, fill="#455a63")
            for index, start in enumerate((0, 10, 20)):
                stat = scores[prompt["id"], arm, start]
                cells = (
                    f"{start}–{start + 10}",
                    f"{float(stat['flow_px']):.1f}",
                    f"{float(stat['musiq']):.1f}",
                )
                for x, value in zip((8, 81, 156), cells):
                    draw.text(
                        (x, y + 57 + index * 23), value, font=font, fill="#273c45"
                    )
        elif scores is not None:
            stat = scores[prompt["id"], arm, 20]
            draw.text(
                (8, y + 37),
                f"主体  {float(stat['subject_pct']):.2f}",
                font=font,
                fill="#273c45",
            )
            draw.text(
                (8, y + 64),
                f"MUSIQ  {float(stat['musiq']):.2f}",
                font=font,
                fill="#273c45",
            )
            draw.text(
                (8, y + 91),
                f"RAFT  {float(stat['flow_px']):.2f} px",
                font=font,
                fill="#273c45",
            )
        video = itemfile(prompt, arm, "videos")
        reader = cv2.VideoCapture(str(video))
        try:
            if (reader.get(cv2.CAP_PROP_FRAME_COUNT), reader.get(cv2.CAP_PROP_FPS)) != (
                489,
                16,
            ):
                raise ValueError(f"Unexpected video geometry for {video}")
            for col, frame in enumerate(frames):
                reader.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, bgr = reader.read()
                if not ok or bgr.shape != (480, 832, 3):
                    raise ValueError(f"Missing frame {frame} in {video}")
                image = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
                sheet.paste(
                    Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
                    (left + col * (width + 3), y),
                )
        finally:
            reader.release()
    sheet.save(FIGS / filename, quality=94)


def camera_sheet(prompts, labels, font, bold):
    import cv2
    from motion_checks import CAMERA

    chosen = [p for p in prompts if p["source_line"] in CAMERA]
    if len(chosen) != len(CAMERA):
        raise ValueError("Incomplete camera examples")
    tile_w, tile_h = 171, 99
    margin, block_w, block_h = 46, 746, 383
    page = Image.new("RGB", (2 * block_w, 3 * block_h), "white")
    draw = ImageDraw.Draw(page)
    for index, p in enumerate(chosen):
        x, y = (index % 2) * block_w, (index // 2) * block_h
        draw.text(
            (x + 7, y + 4),
            f"M{p['source_line']:03d}   {labels[str(p['id'])]}",
            font=bold,
            fill="#203740",
        )
        for row, frame in enumerate((0, 240, 480)):
            draw.text(
                (x + 3, y + 66 + row * (tile_h + 2)),
                f"{frame // 16} s",
                font=font,
                fill="#394e55",
            )
        for col, arm in enumerate(ARMS):
            xpos = x + margin + col * (tile_w + 3)
            name, color, _ = SERIES[arm]
            draw.text((xpos, y + 34), name, font=font, fill=color)
            reader = cv2.VideoCapture(str(itemfile(p, arm, "videos")))
            try:
                for row, frame in enumerate((0, 240, 480)):
                    reader.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, bgr = reader.read()
                    if not ok or bgr.shape != (480, 832, 3):
                        raise ValueError(
                            f"Missing camera frame M{p['source_line']} {arm} {frame}"
                        )
                    pixels = cv2.resize(
                        bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA
                    )
                    page.paste(
                        Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)),
                        (xpos, y + 64 + row * (tile_h + 2)),
                    )
            finally:
                reader.release()
    page.save(FIGS / "camera-directions.jpg", quality=94)


def main(first_pair=False, only=None):
    FIGS.mkdir(parents=True, exist_ok=True)
    prompts = read(BASE / "prompts_heldout.json")
    by_id = {r["id"]: r for r in prompts}
    labels = read(BASE / "labels.json")
    if not first_pair and only not in ("frames", "camera"):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        fonts = {f.name for f in font_manager.fontManager.ttflist}
        family = next(
            f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts
        )
        plt.rcParams["font.family"] = family
        trends(plt)
        differences(plt, prompts, labels)
    if only == "charts":
        return
    import cv2

    cv2.setNumThreads(1)
    normal_font = "msyh.ttc" if os.name == "nt" else "NotoSansCJK-Regular.ttc"
    strong_font = "msyhbd.ttc" if os.name == "nt" else "NotoSansCJK-Bold.ttc"
    font, bold = (
        ImageFont.truetype(normal_font, 17),
        ImageFont.truetype(strong_font, 20),
    )
    if first_pair:
        first = prompts[0]
        picture_rows(
            first,
            labels[str(first["id"])],
            ("attention", "capped"),
            None,
            "first-pair.jpg",
            font,
            bold,
        )
        return
    if only in (None, "camera"):
        camera_sheet(prompts, labels, font, bold)
    if only == "camera":
        return
    selection = read(OUT / "case-selection.json")
    scores = {
        (int(r["id"]), r["method"], int(r["start"])): r
        for r in table("per-video-segments.csv")
    }
    for pid in selection["largest_subject"] + selection["smallest_subject"]:
        picture_rows(
            by_id[pid], labels[str(pid)], ARMS, scores, f"case-{pid}.jpg", font, bold
        )
    for pid in selection["largest_motion_gap"]:
        picture_rows(
            by_id[pid],
            labels[str(pid)],
            ("attention", "causal_official_long"),
            scores,
            f"motion-{pid}.jpg",
            font,
            bold,
            motion_windows=True,
        )
    sys.path.insert(0, str(BASE.parent / "cache-analysis"))
    from motion_examples import main as development_motion

    development_motion(output=FIGS, frames=tuple(range(0, 481, 80)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--first-pair", action="store_true")
    mode.add_argument("--only", choices=("charts", "frames", "camera"))
    args = parser.parse_args()
    main(args.first_pair, args.only)
