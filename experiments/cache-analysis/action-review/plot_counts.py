"""Plot the visible actor, terminal action and destination evidence on one shared scale."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


HERE = Path(__file__).resolve().parent
ARMS = [
    ("causal_sliding", "普通滑窗"),
    ("attention", "Deep Forcing"),
    ("mixture", "朴素融合"),
    ("capped", "单帧限额"),
    ("causal_official_long", "官方长视频版"),
]
COLORS = ("#16696a", "#ba7145", "#e1e6e6")


def main():
    with (HERE / "method-counts.csv").open(encoding="utf-8") as stream:
        scores = {r["method"]: r for r in csv.DictReader(stream)}
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(
        f
        for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "SimSun")
        if f in fonts
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.99, bottom=0.23, top=0.78, wspace=0.10)
    titles = ["七帧均可见所需主体", "可确认片尾核心动作", "可确认指定目的地或终态"]
    for panel, (ax, title) in enumerate(zip(axes, titles)):
        ax.set_title(
            title, loc="left", color="#203039", weight="bold", fontsize=12, pad=10
        )
        for y, (method, _) in enumerate(ARMS):
            row = scores[method]
            if panel == 0:
                counts = [int(row["fully_visible"]), 24 - int(row["fully_visible"])]
                colors = (COLORS[0], COLORS[2])
            else:
                key = "action" if panel == 1 else "target"
                counts = [int(row[f"{key}_{label}"]) for label in "YNU"]
                colors = COLORS
            start = 0
            for n, color in zip(counts, colors):
                if n:
                    ax.barh(y, n, left=start, color=color, height=0.64)
                    ax.text(
                        start + n / 2,
                        y,
                        str(n),
                        ha="center",
                        va="center",
                        color="#ffffff" if color != COLORS[2] else "#465456",
                        fontsize=9,
                        weight="semibold",
                    )
                start += n
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 8, 16, 24])
        ax.tick_params(axis="both", length=0, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=0.6, color="#e5e9e9")
        ax.spines[:].set_visible(False)
    axes[0].set_yticks(range(len(ARMS)), [label for _, label in ARMS])
    axes[0].invert_yaxis()
    fig.text(
        0.117, 0.07, "左图浅灰表示部分时刻可见或均不可辨。", fontsize=9, color="#536368"
    )
    x = 0.43
    for label, color in zip(("确认", "可见其他状态", "难以判定"), COLORS):
        fig.text(x, 0.07, "●", color=color, fontsize=11)
        fig.text(x + 0.018, 0.07, label, fontsize=9, color="#344448")
        x += 0.11
    fig.savefig(HERE / "action-counts.png", dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
