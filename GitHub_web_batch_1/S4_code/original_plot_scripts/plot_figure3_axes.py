"""Three logical axes from accepted erasure-flag evaluations (CPU postprocessing)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


AXES = {"X": ("plus", "minus"), "Y": ("plus_i", "minus_i"), "Z": ("zero", "one")}
METHODS = {
    "taas": ("TAAS", "#FF6B6B", "-"),
    "standard_sbs": ("Fixed sBs", "#4ECDC4", "-."),
    "taas_history_zero": ("History zeroed", "#45B7D1", "--"),
    "no_qec_same_time": ("No QEC", "#F7A072", ":"),
}
ENVS = ("retained", "reset")
SEEDS = {2, 24, 52}


def extract(rows):
    t = np.array([r["time"] for r in rows])
    if ([r["half_round"] for r in rows] != list(range(77)) or not np.isfinite(t).all()
            or t[0] != 0 or not np.isclose(t[-1], 369.1, rtol=0, atol=1e-9)
            or not (np.diff(t) > 0).all() or any(r["decoder"] != "erasure_flag" for r in rows)):
        raise ValueError("Unexpected time grid or decoder")
    curves = []
    for names in AXES.values():
        f, s = [np.array([[row[key][name] for name in names] for row in rows])
                for key in ("six_state_fidelities_unconditional", "six_state_code_population")]
        if not (np.isfinite(f).all() and np.isfinite(s).all()
                and (f >= -1e-9).all() and (f <= s + 1e-9).all() and (s <= 1+1e-9).all()):
            raise ValueError("Invalid six-state data")
        curves.append(np.array([f.mean(axis=1), (2*f-s).mean(axis=1)]))
    curves = np.array(curves)  # axis, observable, time
    population = np.array([r["mean_code_population"] for r in rows])
    reconstructed_fe = (population + curves[:, 1].sum(axis=0)) / 4
    if not np.allclose(reconstructed_fe, [r["entanglement_fidelity"] for r in rows], atol=1e-9, rtol=0):
        raise ValueError("Pauli axes disagree with the accepted channel fidelity")
    return t, curves


def crossing(t, y, q):
    below = np.flatnonzero(y < q)
    if not len(below):
        return None
    i = below[0]
    if i == 0:
        return float(t[0])
    return float(np.interp(q, y[i-1:i+1][::-1], t[i-1:i+1][::-1]))


def write_csv(path, header, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results_cavity_recovered"))
    parser.add_argument("--out", type=Path, default=Path.home() / "taas_figures" / "figure3")
    args = parser.parse_args()
    report = json.loads((args.results / "FAST_VALIDATION_ACCEPTED.json").read_bytes())
    if report["numerical_acceptance_passed"] is not True:
        raise ValueError("Final acceptance pending")
    audits = {(a["environment"], a["case"]): a for a in report["audits"]}
    groups = {}
    grid = None
    for m in report["metrics"]:
        env, method, case = m["environment"], m["method"], m["case"]
        if method not in METHODS:
            continue
        audit = audits[env, case]
        n, p, q = audit["settings"]["main"]
        if audit["passed"] is not True or [n, p] != [m["N"], m["Np"]]:
            raise ValueError(f"Main setting mismatch: {env}/{case}")
        directory = args.results / "cases" / env / case / f"N{n}_P{p}_Q{q}_S2"
        data = (directory / "evaluation.json").read_bytes()
        complete = json.loads((directory / "COMPLETE.json").read_bytes())
        if complete["hashes"]["evaluation.json"] != hashlib.sha256(data).hexdigest():
            raise ValueError(f"Invalid evaluation checksum: {directory}")
        rows = json.loads(data)["rows"]
        t, curves = extract(rows)
        if grid is None:
            grid = t
        if not np.array_equal(grid, t) or abs(rows[-1]["entanglement_fidelity"]-m["Fe_H"]) > 1e-12:
            raise ValueError(f"Trajectory mismatch: {directory}")
        seed = m["seed"] if method in ("taas", "taas_history_zero") else None
        group = groups.setdefault((env, method), {})
        if seed in group:
            raise ValueError(f"Duplicate case: {directory}")
        group[seed] = curves

    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "legend.frameon": False})
    fig, panels = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(7.2, 4.25))
    sources, metrics = [], []
    for i, env in enumerate(ENVS):
        for method, (label, color, style) in METHODS.items():
            group = groups[env, method]
            if set(group) != (SEEDS if method in ("taas", "taas_history_zero") else {None}):
                raise ValueError(f"Incomplete group: {env}/{method}")
            average = np.mean(list(group.values()), axis=0)
            for j, axis in enumerate(AXES):
                ax = panels[i, j]
                f, contrast = average[j]
                ax.plot(grid, f, color=color, ls=style, lw=1.5, label=label)
                sources.extend((env, method, axis, time, a, b, len(group))
                               for time, a, b in zip(grid, f, contrast))
                for k, metric in enumerate(("fidelity_first_below_0.80", "contrast_first_below_initial_over_e")):
                    times = [crossing(grid, c[j,k], 0.80 if k == 0 else c[j,k,0]/np.e)
                             for c in group.values()]
                    observed = [v for v in times if v is not None]
                    censored = len(times)-len(observed)
                    lower = (sum(observed)+censored*grid[-1])/len(times)
                    metrics.append((env, method, axis, metric, len(times), censored,
                                    None if censored else lower, lower, grid[-1]))
                if method == "taas":
                    ax.axhline(0.80, color="#999999", lw=.6, ls="--", zorder=0)
                    ax.set_title(f"{env.capitalize()} · {axis}")
                    ax.spines[["top", "right"]].set_visible(False)
                    ax.set_xlim(grid[0], grid[-1])
    for ax in panels[-1]:
        ax.set_xlabel("Storage time (sim. units)")
    for ax in panels[:,0]:
        ax.set_ylabel("Axis-averaged state fidelity")
    fig.legend(*panels[0,0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(args.out / "Figure3_axes.pdf")
    fig.savefig(args.out / "Figure3_axes.png", dpi=600)
    plt.close(fig)
    write_csv(args.out/"axis_curves_mean.csv",
              ["environment","method","axis","time","F_axis","C_axis","n"], sources)
    write_csv(args.out/"axis_times_mean.csv",
              ["environment","method","axis","metric","n","n_right_censored",
               "mean_time","mean_time_lower_bound","H"], metrics)
    print(f"{args.out.resolve()} | {len(sources)} curve rows, {len(metrics)} time summaries")


if __name__ == "__main__":
    main()
