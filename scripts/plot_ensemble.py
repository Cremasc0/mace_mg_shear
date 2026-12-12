"""Plot fixed vs relaxed B and G for the replica ensemble.

Reads results/ensemble_5replicas.json and writes
figures/01_ensemble_moduli.png at 300 DPI.
"""

from __future__ import annotations

import os

for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_var] = "6"

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
STRAINS = ["0.001", "0.002", "0.005"]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/ensemble_5replicas.json")
    parser.add_argument("--output", default="figures/01_ensemble_moduli.png")
    args = parser.parse_args()
    input_path = REPO_ROOT / args.input
    output_path = REPO_ROOT / args.output
    with input_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    replicas = payload["replicas"]
    seeds = [replica["seed"] for replica in replicas]
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(seeds)))

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(9.0, 9.2),
        constrained_layout=False,
        sharex=False,
    )
    for row, strain in enumerate(STRAINS):
        for col, (quantity, ylabel) in enumerate(
            (("B", "B (GPa)"), ("G", "G (GPa)"))
        ):
            ax = axes[row, col]
            fixed_values = []
            relaxed_values = []
            for index, replica in enumerate(replicas):
                result = replica["strains"][strain]
                fixed = float(result[f"{quantity}_fixed_GPa"])
                relaxed = float(result[f"{quantity}_relaxed_GPa"])
                fixed_values.append(fixed)
                relaxed_values.append(relaxed)
                ax.plot(
                    [0, 1],
                    [fixed, relaxed],
                    color=colors[index],
                    marker="o",
                    markersize=4.0,
                    linewidth=1.0,
                    alpha=0.65,
                    label=f"seed {replica['seed']}",
                    zorder=2,
                )
            fixed_mean = float(np.mean(fixed_values))
            relaxed_mean = float(np.mean(relaxed_values))
            fixed_sd = float(np.std(fixed_values, ddof=1)) if len(fixed_values) > 1 else 0.0
            relaxed_sd = float(np.std(relaxed_values, ddof=1)) if len(relaxed_values) > 1 else 0.0
            ax.errorbar(
                [0, 1],
                [fixed_mean, relaxed_mean],
                yerr=[fixed_sd, relaxed_sd],
                fmt="s",
                color="black",
                markersize=7,
                capsize=4,
                linewidth=1.4,
                zorder=5,
            )
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["fixed", "relaxed"])
            ax.set_xlim(-0.35, 1.35)
            ax.set_title(f"{quantity}, ε = {strain}", fontsize=10)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25, linewidth=0.6)
            ax.tick_params(labelsize=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.965),
    )
    fig.suptitle(
        f"Fixed-atom vs relaxed-atom moduli across {len(replicas)} "
        "108-atom Cu-Zr-Al glasses",
        fontsize=12,
        y=0.995,
    )
    fig.text(
        0.5,
        0.012,
        "Points: individual replicas; black squares/error bars: mean ± SD.",
        ha="center",
        fontsize=8,
        color="0.35",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {output_path.relative_to(REPO_ROOT).as_posix()} at 300 DPI")


if __name__ == "__main__":
    main()
