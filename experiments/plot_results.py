"""Rebuild the README figure from aggregate counts and paired intervals."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK = "#162e44"
BLUE = "#18699b"
ORANGE = "#ae471b"


def rows(table):
    with (ROOT / f"tables/{table}.csv").open() as stream:
        return list(csv.DictReader(stream))


def main():
    mpl.rcParams.update(
        {
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 11,
            "font.family": "DejaVu Sans",
        }
    )
    labels = ["Clef", "Qwen3.8-27B", "GLiDE-27B", "Kev-27B", "Laya-421M", "Karpo-31B"]
    panel = rows("massive")
    models = list(dict.fromkeys(r["model"] for r in panel))
    decisions = {
        r["model"]: r
        for r in rows("decisions")
        if r["dataset"] == "massive" and r["score"] == "lac"
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.55), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.18, top=0.81, wspace=0.31)
    left.set_yticks(range(6), labels)
    left.set_ylim(5.55, -0.58)
    for ax, title, caption, limits, ticks in (
        (
            left,
            "Coverage gap on retrieval hits",
            "High minus low, percentage points",
            (-10, 18),
            [-10, -5, 0, 5, 10, 15],
        ),
        (
            right,
            "Change in automatic errors",
            "Grouped minus pooled, per 1,000 lists",
            (-112, 90),
            [-100, -50, 0, 50],
        ),
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=13, pad=30)
        ax.text(0, 1.05, caption, transform=ax.transAxes, color="#496175", fontsize=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_xticks(ticks)
        ax.set_xlim(*limits)
        ax.grid(axis="x", linewidth=0.75, color="#dde6ec")
        ax.axvline(0, color="#7d94a6", linewidth=1.1)
        ax.axhline(1.52, color="#acbdca", linestyle=(0, (4, 4)), linewidth=0.9)
    for i, model in enumerate(models):
        for rule, color, dy, marker, label in [
            ("pool", BLUE, -0.13, "o", "Pooled LAC"),
            ("K_gap", ORANGE, 0.13, "s", "Grouped LAC"),
        ]:
            high, low = [r for r in panel if r["model"] == model and r["rule"] == rule]
            assert (high["group"], low["group"]) == ("high", "low")
            point = 100 * (
                int(high["covered"]) / int(high["hits"]) - int(low["covered"]) / int(low["hits"])
            )
            bounds = [100 * float(high[k]) for k in ("gap_low", "gap_high")]
            left.plot(bounds, [i + dy] * 2, lw=1.8, color=color)
            left.plot(point, i + dy, marker, color=color, ms=6.4, label=label if i == 0 else None)
        d = decisions[model]
        point = 1000 * (int(d["wrong_after"]) - int(d["wrong_before"])) / int(d["n"])
        bounds = [float(d[k]) for k in ("delta_wrong_1000_lo", "delta_wrong_1000_hi")]
        right.plot(bounds, [i] * 2, lw=1.8, color=INK)
        right.plot(point, i, "D", color=INK, ms=5.8)
        right.text(bounds[1] + 6, i, f"{point:+.1f}", va="center", fontsize=9.6)
    left.legend(
        loc="upper left",
        bbox_to_anchor=(-0.04, -0.11),
        ncol=2,
        frameon=False,
        handlelength=1,
        handletextpad=0.4,
        fontsize=10,
    )
    right.text(
        0,
        -0.19,
        "MASSIVE en-US    /    K = 20    /    5,858 lists",
        transform=right.transAxes,
        fontsize=10,
        color="#496175",
    )
    fig.savefig(ROOT / "tables/overview.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
