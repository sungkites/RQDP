"""Create vector line figures directly from the audited revision summaries."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from common import OUT

FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

COLORS = {"Static": "#777777", "Residual": "#647687", "RQDP": "#253949",
          "Flights": "#253949", "UniAssets": "#647687",
          "Hospital": "#9b8175", "Beers": "#51665b"}
STYLES = {"Static": ("o", ":"), "Residual": ("s", "--"), "RQDP": ("D", "-"),
          "Flights": ("o", "-"), "UniAssets": ("s", "--"),
          "Hospital": ("^", "-.") , "Beers": ("D", ":")}
LABELS = {"flights": "Flights", "assets": "UniAssets", "hospital": "Hospital",
          "beers": "Beers"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                     "axes.linewidth": .7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42,
                     "ps.fonttype": 42, "savefig.pad_inches": .08})


def load(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, stem, provenance):
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight")
    svg = FIG / f"{stem}.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())
                   + "\n", encoding="utf-8")
    (FIG / f"{stem}.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    plt.close(fig)


def figure_completion():
    exact = [row for row in load("exp2_anytime_completion.csv") if row["cutoff_s"] == "60"]
    residual = [row for row in load("exp5_residual_completion.csv") if row["cutoff_s"] == "60"]
    paired = load("exp5_ablation_paired.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={"wspace": .33})
    for method, source in (("Static", exact), ("Residual", residual), ("RQDP", exact)):
        key = method.lower()
        points = sorted((int(row["size"]), float(row["completion_rate"]))
                        for row in source if row["method"] == key)
        marker, style = STYLES[method]
        axes[0].plot(*zip(*points), marker=marker, linestyle=style,
                     color=COLORS[method], linewidth=1.4, markersize=4.5, label=method)
    axes[0].set(xlabel="Records per task", ylabel="Completed within 60 s",
                xticks=[16, 24, 32], ylim=(.6, 1.02))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False, loc="lower left", fontsize=7.4)
    axes[0].set_title("a", loc="left", fontweight="bold", pad=4)
    for dataset in ("flights", "assets", "hospital", "beers"):
        points = sorted((int(row["size"]), float(row["median_residual_over_rqdp_expanded"]))
                        for row in paired if row["dataset"] == dataset)
        marker, style = STYLES[LABELS[dataset]]
        axes[1].plot(*zip(*points), marker=marker, linestyle=style,
                     color=COLORS[LABELS[dataset]], linewidth=1.25, markersize=4,
                     label=LABELS[dataset])
    axes[1].axhline(1, color="#b7b7b7", linewidth=.65)
    axes[1].set(xlabel="Records per task", ylabel="Residual / RQDP expanded states",
                xticks=[16, 24, 32])
    axes[1].legend(frameon=False, fontsize=6.7, loc="upper left")
    axes[1].set_title("b", loc="left", fontweight="bold", pad=4)
    for ax in axes:
        ax.grid(axis="y", color="#e4e4e4", linewidth=.5)
        ax.set_axisbelow(True)
    save(fig, "exp5_completion_ablation",
         {"source": ["exp2_anytime_completion.csv", "exp5_residual_completion.csv",
                     "exp5_ablation_paired.csv"],
          "panel_a": "All planned tasks included in denominator at each size.",
          "panel_b": "Median expanded-state ratio only on mutually completed task pairs."})


def figure_thresholds():
    rows = load("exp7_thresholds_summary.csv")
    pairs = ["2-2", "4-4", "6-6", "2-6", "6-2"]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.35), sharex=True, sharey=True,
                             gridspec_kw={"hspace": .28, "wspace": .22})
    for index, dataset in enumerate(("flights", "assets", "hospital", "beers")):
        ax = axes.flat[index]
        subset = {row["thresholds"]: row for row in rows if row["dataset"] == dataset}
        values = [float(subset[pair]["mean_rbg_minus_optimal_worst"]) for pair in pairs]
        label = LABELS[dataset]
        marker, style = STYLES[label]
        ax.plot(range(len(pairs)), values, marker=marker, linestyle=style,
                color=COLORS[label], linewidth=1.35, markersize=4.2)
        ax.set_title(label, fontsize=8.5, pad=2)
        ax.set_xticks(range(len(pairs)), [pair.replace("-", ",") for pair in pairs])
        ax.set_ylim(-.08, 1.78)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="y", color="#e4e4e4", linewidth=.5)
        ax.set_axisbelow(True)
        ax.text(.02, .97, "abcd"[index], transform=ax.transAxes, va="top", fontweight="bold")
    fig.supxlabel("Threshold pair $(k_1, k_2)$", y=.02, fontsize=8.5)
    fig.supylabel("Mean RBG minus optimal worst cost (records)", x=.02, fontsize=8.5)
    save(fig, "exp7_threshold_sensitivity",
         {"source": ["exp7_thresholds_summary.csv"],
          "unit": "Fixed size-eight batch; each point is the mean of mutually completed RQDP/RBG pairs.",
          "paired_n": {row["dataset"] + ":" + row["thresholds"]: [int(row["n_paired"]),
                                                             int(row["n_total"])] for row in rows}})


def figure_large_gap():
    rows = load("exp8_large_worst_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={"wspace": .3})
    for dataset in ("flights", "assets", "hospital", "beers"):
        subset = sorted((row for row in rows if row["dataset"] == dataset),
                        key=lambda row: int(row["size"]))
        label = LABELS[dataset]
        marker, style = STYLES[label]
        xs = [int(row["size"]) for row in subset]
        gaps = [float(row["mean_rbg_minus_optimal_worst"])
                if row["n_paired"] != "0" else float("nan") for row in subset]
        coverage = [int(row["n_paired"]) / int(row["n_total"]) for row in subset]
        axes[0].plot(xs, gaps, marker=marker, linestyle=style, color=COLORS[label],
                     linewidth=1.3, markersize=4.2, label=label)
        axes[1].plot(xs, coverage, marker=marker, linestyle=style, color=COLORS[label],
                     linewidth=1.3, markersize=4.2, label=label)
    axes[0].set(xlabel="Records per task", ylabel="RBG minus optimal worst cost",
                xticks=[16, 24, 32], ylim=(-.2, 6.2))
    axes[1].set(xlabel="Records per task", ylabel="Mutually completed / all tasks",
                xticks=[16, 24, 32], ylim=(-.05, 1.05))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_title("a", loc="left", fontweight="bold", pad=4)
    axes[1].set_title("b", loc="left", fontweight="bold", pad=4)
    axes[1].legend(frameon=False, fontsize=6.9, loc="lower left")
    for ax in axes:
        ax.grid(axis="y", color="#e4e4e4", linewidth=.5)
        ax.set_axisbelow(True)
    save(fig, "exp8_gap_and_coverage",
         {"source": ["exp8_large_worst_summary.csv"],
          "panel_a": "Mean gap on mutually completed exact-policy pairs; Hospital n=32 is missing, not zero.",
          "panel_b": "All planned tasks retained in denominator.",
          "paired_n": {row["dataset"] + ":" + row["size"]: [int(row["n_paired"]),
                                                      int(row["n_total"])] for row in rows}})


if __name__ == "__main__":
    figure_completion()
    figure_thresholds()
    figure_large_gap()
    print("wrote three line figures to", FIG)
