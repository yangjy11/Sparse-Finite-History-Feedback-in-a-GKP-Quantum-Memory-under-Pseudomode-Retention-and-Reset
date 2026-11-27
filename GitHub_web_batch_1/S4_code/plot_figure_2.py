"""Redraw the published Figure 2 quantities from the supplementary CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from rebuild import ROOT


METHODS = {
    "taas": ("SRGS", "#0072b2", "-"),
    "standard_sbs": ("sBs", "#009e73", "-."),
    "taas_history_zero": ("History-zeroed SRGS", "#d55e00", "--"),
    "no_qec_same_time": ("No QEC", "#665c66", ":"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "S2_figure_data/figure_2_entanglement_curves.csv")
    parser.add_argument("--out", type=Path, required=True, help="Output PDF path.")
    args = parser.parse_args()
    with args.data.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axes, ("retained", "reset")):
        panel = [row for row in rows if row["environment"] == name]
        time = [float(row["time"]) for row in panel]
        ax.fill_between(time, [float(row["range_min"]) for row in panel],
                        [float(row["range_max"]) for row in panel], color="0.93", zorder=0)
        ax.axhline(0.8, color="0.42", linewidth=0.8, linestyle="--")
        for method, (label, color, style) in METHODS.items():
            ax.plot(time, [float(row[method + "_mean"]) for row in panel],
                    label=label, color=color, linestyle=style, linewidth=1.45)
        ax.set(title=f"Pseudomode {name}", ylabel=r"$F_e(t)$", xlim=(0, 350))
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Storage time (simulation units)")
    axes[0].legend(ncols=2, fontsize=8, frameon=False, loc="lower left")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)


if __name__ == "__main__":
    main()
