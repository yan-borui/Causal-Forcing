"""Plot prompt-level and temporal MUSIQ differences in the three layer ablations."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

from layer_robustness import ARMS, STUDY
from quota_effects import OUT


NAMES = {
    1: "车间",
    3: "篮球",
    11: "屋顶",
    17: "楼梯",
    22: "游泳池",
    27: "沙丘",
    38: "舞蹈室",
    65: "蜂鸟",
    67: "海龟",
    74: "皮划艇",
    79: "骑车",
    86: "孔雀",
}
ARM_NAMES = ("浅层 0–9", "中层 10–19", "深层 20–29")


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(
        f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts
    )
    rows = read(STUDY / "output/per-prompt-tail.csv")
    tail = {
        (int(r["id"]), r["method"]): float(r["musiq"])
        for r in rows
        if r["sample"] == "seed1"
    }
    matrix = np.asarray([[tail[pid, arm] for arm in ARMS] for pid in NAMES])
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.6, 5.3), gridspec_kw={"width_ratios": (1, 1.42)}
    )
    fig.subplots_adjust(left=0.108, right=0.977, top=0.88, bottom=0.14, wspace=0.38)
    cmap = LinearSegmentedColormap.from_list(
        "quality", ("#8a4435", "#f6f7f4", "#14736f")
    )
    ink, dim = "#20333b", "#52616a"
    left.imshow(
        matrix,
        aspect="auto",
        cmap=cmap,
        norm=TwoSlopeNorm(vmin=-15, vcenter=0, vmax=15),
    )
    left.set_title(
        "末十秒，每条提示词的画质差", loc="left", weight="bold", color=ink, pad=12
    )
    left.set_xticks(range(3), ARM_NAMES, fontsize=9)
    left.set_yticks(
        range(len(NAMES)),
        [f"{pid:03d}  {name}" for pid, name in NAMES.items()],
        fontsize=9,
    )
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            color = "#ffffff" if abs(value) > 9 else ink
            left.text(
                j, i, f"{value:+.1f}", ha="center", va="center", fontsize=9, color=color
            )
    left.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    left.set_yticks(np.arange(-0.5, len(NAMES), 1), minor=True)
    left.grid(which="minor", color="white", linewidth=1)
    left.tick_params(which="both", length=0)

    windows = read(OUT / "layer-quality-windows.csv")
    colors = ("#185f74", "#b66c42", "#677a72")
    for arm, name, color, marker in zip(ARMS, ARM_NAMES, colors, ("o", "s", "^")):
        selected = sorted(
            (r for r in windows if r["method"] == arm), key=lambda r: int(r["start_s"])
        )
        right.plot(
            range(6),
            [float(r["mean"]) for r in selected],
            marker=marker,
            color=color,
            label=name,
            linewidth=2.2,
            markersize=5.2,
        )
    right.set_title(
        "每五秒，12 条提示词的平均画质差", loc="left", weight="bold", color=ink, pad=12
    )
    right.axhline(0, color="#64737b", linewidth=0.9, linestyle="--", zorder=0)
    right.set(
        ylim=(-5.5, 5.1),
        xlim=(-0.18, 5.18),
        ylabel="相对 Deep Forcing 的 MUSIQ 差（分）",
    )
    right.set_xticks(range(6), [f"{s}–{s + 5}" for s in range(0, 30, 5)], fontsize=9)
    right.set_xlabel("视频时段（秒）")
    right.grid(axis="y", color="#dee6e7", linewidth=0.7)
    right.set_axisbelow(True)
    right.tick_params(axis="both", length=0, labelcolor=dim)
    right.legend(
        loc="upper left",
        frameon=False,
        ncol=3,
        fontsize=8,
        handlelength=1.5,
        columnspacing=0.9,
    )
    for axes in (left, right):
        axes.spines[:].set_visible(False)
    fig.savefig(OUT / "layer-quality.png", dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
