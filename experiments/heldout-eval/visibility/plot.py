"""Plot the observations in prompt order. Each cell is one frame of one video."""

import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figures import ARMS, SERIES


STYLE = {"V": ("#87c9bc", ""), "A": ("#f2bb8d", "×"), "U": ("#dee2e6", "?")}


def main():
    with (HERE / "decoded.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    targets = {int(r["source_line"]): r["target"] for r in records}
    panels = {
        (int(r["source_line"]), r["method"]): r["first"] + r["tail"] for r in records
    }
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.7, 8.1), sharey=True)
    fig.subplots_adjust(left=0.16, right=0.99, top=0.85, bottom=0.095, wspace=0.09)
    positions = (0, 1.45, 2.45, 3.45, 4.45, 5.45, 6.45)
    lines = sorted(targets)
    for index, (ax, method) in enumerate(zip(axes, ARMS)):
        ax.set(xlim=(-0.57, 7.1), ylim=(len(lines) - 0.45, -0.55))
        ax.set_title(
            SERIES[method][0], pad=8, weight="bold", color="#253a42", fontsize=13
        )
        for i, line in enumerate(lines):
            for x, code in zip(positions, panels[line, method]):
                color, marker = STYLE[code]
                ax.add_patch(
                    Rectangle(
                        (x - 0.46, i - 0.42), 0.92, 0.84, color=color, linewidth=0
                    )
                )
                if marker:
                    ax.text(
                        x,
                        i,
                        marker,
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="#41372f",
                    )
        ax.axvline(0.70, color="#a8b2b8", linewidth=0.6)
        ax.set_xticks(
            positions, ["0", "20", "22", "24", "26", "28", "29.94"], fontsize=8.5
        )
        ax.xaxis.tick_top()
        ax.set_yticks(
            range(len(lines)), [f"M{n:03d}　{targets[n]}" for n in lines], fontsize=10
        )
        ax.tick_params(axis="both", length=0, pad=4, labelcolor="#364c55")
        ax.tick_params(axis="y", labelleft=index == 0)
        ax.spines[:].set_visible(False)
    fig.legend(
        [Patch(color=STYLE[c][0]) for c in "VAU"],
        ["可确认主体", "画面中未见主体（×）", "难以判断（?）"],
        loc="lower center",
        bbox_to_anchor=(0.56, 0.015),
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.16,
        0.955,
        "独立集每条视频在首帧与末十秒的主体可见性",
        fontsize=17,
        color="#21363e",
        weight="bold",
    )
    fig.text(
        0.16,
        0.918,
        "列标为视频时间（秒），每格为一次画面判读。",
        fontsize=10.5,
        color="#405764",
    )
    fig.savefig(HERE / "visibility.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
