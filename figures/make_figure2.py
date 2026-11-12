"""Sample-derivation flow diagram. usage: python figures/make_figure2.py results/dataset_summary.json figures/figure2_sample_derivation.png"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

S = json.load(open(sys.argv[1], encoding="utf-8"))
OUT = sys.argv[2]
plt.rcParams["font.family"] = "Times New Roman"

healthy = S["healthy_n"]; unhealthy = S["records"] - healthy
hp = 100 * healthy / S["records"]; up = 100 - hp

fig, ax = plt.subplots(figsize=(6.5, 6.6), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
EDGE = "#333333"; FILL = "#F2F2F2"; WHITE = "#FFFFFF"


def box(cx, cy, w, h, text, fill=WHITE, bold_first=True, size=8.6):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="square,pad=0",
                                linewidth=0.9, edgecolor=EDGE, facecolor=fill))
    lines = text.split("\n")
    if bold_first:
        n = len(lines); step = size * 0.34
        top = cy + (n - 1) * step / 2
        for k, ln in enumerate(lines):
            ax.text(cx, top - k * step, ln, ha="center", va="center", fontsize=size,
                    fontweight="bold" if k == 0 else "normal")
    else:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=size, linespacing=1.35)


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=10))


MX, W = 33, 64          # main column centre and width
SX, SW = 84, 30         # side column

# 1 source
box(MX, 91, W, 13, f"Source file: Kaggle Fitness Tracker Dataset (Version 1)\n"
                  f"{S['source_records']:,} daily activity records; {S['users']} simulated users\n"
                  f"1 Jan 2023 to 26 Sep 2025 ({S['records_per_day']:,} records per day)")
# exclusion
arrow(MX, 84.5, MX, 72.5)
ax.plot([MX, SX - SW / 2], [78.5, 78.5], color=EDGE, lw=0.9)
arrow(SX - SW / 2 - 0.01, 78.5, SX - SW / 2, 78.5)
box(SX, 78.5, SW, 10, f"Excluded\nRecords dated 2025\n(n = {S['excluded_after_2024']:,})", fill=FILL, size=8.2)
# 2 two calendar years
box(MX, 67, W, 11, f"Two complete calendar years retained\n1 January 2023 to 31 December 2024\nn = {S['records']:,} records")
# data checks
arrow(MX, 61.5, MX, 49.5)
ax.plot([MX, SX - SW / 2], [55.5, 55.5], color=EDGE, lw=0.9)
box(SX, 55.5, SW, 18, f"Data checks\n(no records removed)\nDuplicate records: {S['duplicate_rows']}\n"
                       f"Workout type 'None': {S['workout_none']:,}\n(coded as 'No Workout')\nOther missing values: 0", fill=FILL, size=8.2)
# 3 final sample
box(MX, 43, W, 13, f"Final analytical sample\n{S['records']:,} daily activity records from {S['users']} users\n"
                  f"{S['records_per_user_min']} to {S['records_per_user_max']} records per user (mean {S['records_per_user_mean']})\n"
                  "Unit of analysis: individual record (not aggregated)", size=8.4)
# label
arrow(MX, 36.5, MX, 29.5)
box(MX, 25.5, W, 8, "Engineered lifestyle label\nWeighted index, Min-Max scaled, threshold 0.5", size=8.4)
arrow(MX - 14, 21.5, MX - 14, 15)
arrow(MX + 14, 21.5, MX + 14, 15)
box(MX - 14, 10.5, 27, 9, f"Healthy\nn = {healthy:,} ({hp:.1f}%)")
box(MX + 14, 10.5, 27, 9, f"Unhealthy\nn = {unhealthy:,} ({up:.1f}%)")

plt.savefig(OUT, bbox_inches="tight", pad_inches=0.05, facecolor="white")
print("saved", OUT)

