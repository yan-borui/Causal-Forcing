"""Compare seat redistribution inside one cache with paired end-video outcomes."""

import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from quota_effects import OUT, PROJECT


def read(file):
    with file.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    # Choose an installed CJK font for PNG export, without downloading fonts.
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(
        f
        for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "SimSun")
        if f in fonts
    )
    plt.rcParams["axes.unicode_minus"] = False
    hist = defaultdict(list)
    for r in read(OUT / "quota-by-video.csv"):
        if r["start"] == "20":
            hist[int(r["id"])].append(
                [float(r["raw_effective"]), float(r["capped_effective"])]
            )
    scores = {}
    for r in read(PROJECT / "sliding-baseline/output/paired-segments.csv"):
        if r["start"] == "20" and r["method"] in ("capped", "mixture"):
            scores[int(r["seed"]), r["method"]] = float(r["subject_pct"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 4.5))
    fig.subplots_adjust(left=0.08, right=0.975, top=0.86, bottom=0.20, wspace=0.33)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#b9c2c7")
        ax.grid(axis="y", color="#e5e9eb", linewidth=0.7)
        ax.set_axisbelow(True)
    ids = sorted(hist)
    per_prompt = np.array([np.mean(hist[pid], axis=0) for pid in ids])
    for value in per_prompt:
        left.plot([0, 1], value, color="#8ab5bb", alpha=0.75, linewidth=1.1)
    avg = per_prompt.mean(axis=0)
    left.plot([0, 1], avg, color="#006777", marker="o", linewidth=2.8)
    for x, y in enumerate(avg):
        left.annotate(
            f"{y:.2f}",
            (x, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color="#004954",
            weight="bold",
        )
    left.set_xticks([0, 1], ["融合排序", "融合排序＋限额"])
    left.set_xlim(-0.18, 1.18)
    left.set_ylabel("有效来源帧数")
    left.set_title("同一候选缓存的筛选结果", loc="left", pad=11)
    values = np.array(
        [
            [
                scores[offset + pid, "capped"] - scores[offset + pid, "mixture"]
                for offset in (24000, 34000)
            ]
            for pid in ids
        ]
    )
    # Same prompts in both seeds. Sort by the two-seed mean only for display.
    order = np.argsort(values.mean(axis=1))
    right.axhline(0, color="#404a50", linewidth=1)
    x = np.arange(len(ids))
    for i, pt in enumerate(values[order]):
        right.plot([i - 0.10, i + 0.10], pt, color="#b4bbc0", zorder=1)
    right.scatter(
        x - 0.10, values[order, 0], color="#006777", marker="o", label="种子组 1", s=24
    )
    right.scatter(
        x + 0.10, values[order, 1], color="#b45d26", marker="D", label="种子组 2", s=20
    )
    right.set_xticks(
        x, [f"{ids[i]:03d}" for i in order], rotation=45, ha="right", fontsize=8
    )
    right.set_xlabel("提示词编号")
    right.set_ylabel("限额相对朴素融合的主体一致性差（百分点）")
    right.set_title("各策略完整生成后的配对结果", loc="left", pad=11)
    right.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(OUT / "quota-and-subject.png", dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
