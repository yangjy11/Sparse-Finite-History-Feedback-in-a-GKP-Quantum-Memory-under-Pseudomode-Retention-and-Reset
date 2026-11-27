"""Run from the frozen-validation project directory after numerical acceptance."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path("results_cavity_recovered")
report = json.loads((root / "FAST_VALIDATION_ACCEPTED.json").read_text())
if report["numerical_acceptance_passed"] is not True:
    raise ValueError("Numerical acceptance is pending")

styles = {
    "taas": ("TAAS", "#FF6B6B", "-"),
    "standard_sbs": ("Fixed sBs", "#4ECDC4", "-."),
    "taas_history_zero": ("TAAS, history zeroed", "#45B7D1", "--"),
    "no_qec_same_time": ("No QEC", "#F7A072", ":"),
}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.45), sharex=True, sharey=True)
grid = None
curve_rows = []
for ax, env in zip(axes, ("retained", "reset")):
    for method, (label, color, style) in styles.items():
        curves = []
        for m in report["metrics"]:
            if (m["environment"], m["method"]) != (env, method):
                continue
            setting = f"N{m['N']}_P{m['Np']}_Q1_S2"
            path = root / "cases" / env / m["case"] / setting / "evaluation.json"
            rows = json.loads(path.read_text())["rows"]
            if [r["half_round"] for r in rows] != list(range(77)):
                raise ValueError(f"Incomplete trajectory: {path}")
            t = np.array([r["time"] for r in rows])
            fe = np.array([r["entanglement_fidelity"] for r in rows])
            if grid is None:
                grid = t
            if not np.array_equal(t, grid) or not np.all(np.diff(t) > 0):
                raise ValueError(f"Unexpected time grid: {path}")
            if not np.isfinite(fe).all() or not np.isclose(fe[-1], m["Fe_H"], atol=1e-12, rtol=0):
                raise ValueError(f"Invalid fidelity or endpoint: {path}")
            curves.append(fe)
        expected = 1 if method in ("standard_sbs", "no_qec_same_time") else 3
        if len(curves) != expected:
            raise ValueError(f"Expected {expected} trajectories for {env}/{method}")
        mean_fe = np.mean(curves, axis=0)
        sd_fe = np.std(curves, axis=0, ddof=1) if expected > 1 else [None] * len(grid)
        curve_rows.extend((env, method, float(t), float(fe), None if sd is None else float(sd), expected)
                          for t, fe, sd in zip(grid, mean_fe, sd_fe))
        ax.plot(grid, mean_fe, label=label, color=color,
                linestyle=style, linewidth=1.4)
    ax.set(title=env.capitalize(), xlabel="Storage time", xlim=(grid[0], grid[-1]))
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel(r"Entanglement fidelity $F_e(t)$")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
           frameon=False)
fig.tight_layout(rect=(0, 0.17, 1, 1))
out = Path.home() / "taas_figures"
out.mkdir(exist_ok=True)
with (out / "Fe_curves_mean.csv").open("w", newline="", encoding="utf-8-sig") as handle:
    writer = csv.writer(handle)
    writer.writerow(["environment", "method", "time", "Fe_mean", "Fe_sd", "n"])
    writer.writerows(curve_rows)
fig.savefig(out / "Fe_full_curves.pdf", bbox_inches="tight")
fig.savefig(out / "Fe_full_curves.svg", bbox_inches="tight")
fig.savefig(out / "Fe_full_curves.png", dpi=600, bbox_inches="tight")
print(out)
