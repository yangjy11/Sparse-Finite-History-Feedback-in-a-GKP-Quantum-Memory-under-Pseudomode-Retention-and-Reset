"""Figure 2 from accepted frozen-policy runs. Run from the project directory."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ENVS = ("retained", "reset")
SEEDS = (2, 24, 52)
MARKERS = ("o", "s", "D")
THRESHOLDS = (0.75, 0.80, 0.85)
PRIMARY = 0.80
LEARNED = ("taas", "taas_history_zero")
BASELINES = ("standard_sbs", "no_qec_same_time")
STYLE = {
    "taas": ("TAAS", "#FF6B6B"),
    "standard_sbs": ("Fixed sBs", "#4ECDC4"),
    "taas_history_zero": ("History zeroed", "#45B7D1"),
    "no_qec_same_time": ("No QEC", "#F7A072"),
}


def first_crossing(t, fe, q):
    below = np.flatnonzero(fe < q)
    if not below.size:
        return None
    i = below[0]
    if i == 0:
        return float(t[0])
    fraction = (fe[i-1] - q) / (fe[i-1] - fe[i])
    return float(t[i-1] + fraction * (t[i] - t[i-1]))


def load_times(root):
    report = json.loads((root / "FAST_VALIDATION_ACCEPTED.json").read_bytes())
    if report["numerical_acceptance_passed"] is not True:
        raise ValueError("Final numerical acceptance is required")
    audits = {(a["environment"], a["case"]): a for a in report["audits"]}
    records, times = [], {}
    grid = None
    for m in report["metrics"]:
        method, env = m["method"], m["environment"]
        if method not in STYLE:
            continue
        audit = audits[env, m["case"]]
        n, p, partitions = audit["settings"]["main"]
        if audit["passed"] is not True or (n, p) != (m["N"], m["Np"]):
            raise ValueError(f"Invalid main setting: {m['case']}")
        path = root / "cases" / env / m["case"] / f"N{n}_P{p}_Q{partitions}_S2" / "evaluation.json"
        data = path.read_bytes()
        digest = json.loads(path.with_name("COMPLETE.json").read_bytes())["hashes"]["evaluation.json"]
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Evaluation checksum mismatch: {path}")
        rows = json.loads(data)["rows"]
        t = np.array([r["time"] for r in rows])
        fe = np.array([r["entanglement_fidelity"] for r in rows])
        if grid is None:
            grid = t
        if ([r["half_round"] for r in rows] != list(range(77))
                or not np.isfinite(t).all() or not np.array_equal(t, grid)
                or t[0] != 0 or not np.isclose(t[-1], 369.1, rtol=0, atol=1e-9)
                or not np.all(np.diff(t) > 0) or not np.isfinite(fe).all()
                or not np.isclose(fe[-1], m["Fe_H"], atol=1e-12, rtol=0)):
            raise ValueError(f"Invalid trajectory: {path}")
        seed = m["seed"] if method in LEARNED else None
        for q in THRESHOLDS:
            key = (env, method, seed, q)
            if key in times:
                raise ValueError(f"Duplicate trajectory: {key}")
            times[key] = first_crossing(t, fe, q)
            records.append(dict(environment=env, method=method, seed=seed, q=q,
                                T_q=times[key], right_censored=times[key] is None,
                                H=t[-1], source=str(path.relative_to(root))))
    expected = {(env, method, seed, q) for env in ENVS for method in STYLE
                for seed in (SEEDS if method in LEARNED else (None,)) for q in THRESHOLDS}
    if set(times) != expected:
        raise ValueError("Method, environment or seed coverage differs from the protocol")
    return times, records, float(grid[-1])


def save_table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results_cavity_recovered"))
    parser.add_argument("--out", type=Path, default=Path.home() / "taas_figures" / "figure2")
    args = parser.parse_args()
    times, records, horizon = load_times(args.results)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "legend.frameon": False})
    fig, axes = plt.subplots(2, 2, sharey="row", figsize=(7.2, 5.4))
    gains = []
    for col, env in enumerate(ENVS):
        ax, bx = axes[:, col]
        ax.set_title(env.capitalize())
        for i, seed in enumerate(SEEDS):
            for method, offset in zip(LEARNED, (-0.09, 0.09)):
                v = times[env, method, seed, PRIMARY]
                ax.plot(i+offset, horizon if v is None else v,
                        marker="^" if v is None else "o", color=STYLE[method][1],
                        markeredgecolor="#333333", markeredgewidth=0.5, linestyle="none")
        for method, line in zip(BASELINES, ("--", ":")):
            base = times[env, method, None, PRIMARY]
            ax.axhline(horizon if base is None else base, color=STYLE[method][1], ls=line)
            if base is None:
                ax.plot(2.3, horizon, "^", color=STYLE[method][1])
            for seed, marker, offset in zip(SEEDS, MARKERS, (-0.003, 0, 0.003)):
                values = []
                for q in THRESHOLDS:
                    a, b = times[env, "taas", seed, q], times[env, method, None, q]
                    gain = a/b if a is not None and b is not None and b > 0 else None
                    values.append(np.nan if gain is None else gain)
                    gains.append(dict(environment=env, seed=seed, q=q, comparator=method,
                                      T_TAAS=a, T_comparator=b, gain=gain,
                                      TAAS_right_censored=a is None, comparator_right_censored=b is None))
                bx.plot(np.array(THRESHOLDS)+offset, values, marker=marker, markersize=4,
                        color=STYLE[method][1], markeredgecolor="#333333", markeredgewidth=0.5,
                        ls=line, lw=1)
        ax.set(xticks=range(3), xticklabels=SEEDS, xlabel="Outer seed", xlim=(-0.4, 2.4))
        ax.set_ylim(bottom=0)
        bx.axhline(1, color="#555555", lw=0.8)
        bx.set(xticks=THRESHOLDS, xticklabels=[f"{q:.2f}" for q in THRESHOLDS],
               xlabel=r"Fidelity threshold $q$")
        for panel in (ax, bx):
            panel.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel(r"Storage time $T_{0.80}$ (sim. units)")
    axes[1, 0].set_ylabel(r"$T_q$(TAAS) / $T_q$(baseline)")
    for ax, letter in zip(axes[:, 0], "ab"):
        ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=11)
    handles = [Line2D([], [], color=STYLE[m][1], label=STYLE[m][0],
                      marker="o" if m in LEARNED else "", ls=ls)
               for m, ls in zip((*LEARNED, *BASELINES), ("none", "none", "--", ":"))]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.045), ncol=4)
    seeds = [Line2D([], [], marker=mark, ls="none", color="#555555", label=f"Seed {s}")
             for s, mark in zip(SEEDS, MARKERS)]
    fig.legend(handles=seeds, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0.02, 0.10, 1, 1))
    args.out.mkdir(parents=True, exist_ok=True)
    save_table(args.out / "threshold_times.csv", records)
    save_table(args.out / "paired_gains.csv", gains)
    fig.savefig(args.out / "Figure2.pdf", bbox_inches="tight")
    fig.savefig(args.out / "Figure2.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"{args.out.resolve()} | {len(records)} threshold times, {len(gains)} gains")
    print("Right-censored times:", sum(r["right_censored"] for r in records))


if __name__ == "__main__":
    main()
