"""Read-only 5-replica aggregation for the tightened Cu-Zr-Al glass pilot.

Reads:
  * results/convergence_check.json          (seed 42, tight p0 + three amplitudes)
  * results/seed_<S>_elastic.json           (seeds 43-46)

Writes:
  * results/ensemble_5replicas.json
  * ENSEMBLE_REPORT.md

No MD, no model loading, no structure modification.  The script refuses to
write the 5-replica outputs unless all five seeds are present, unless
--allow-partial is explicitly requested.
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

import argparse
import json
import math
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
STRAINS = ["0.001", "0.002", "0.005"]
STZ_THRESHOLD_MEV_PER_ATOM = 0.5


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def input_path(seed: int) -> Path:
    if seed == 42:
        return REPO_ROOT / "results/convergence_check.json"
    return REPO_ROOT / f"results/seed_{seed}_elastic.json"


def stats(values: list[float]) -> dict:
    values = [float(value) for value in values]
    n = len(values)
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if n >= 2 else 0.0
    sem = sd / math.sqrt(n) if n >= 1 else 0.0
    return {
        "n": n,
        "mean": float(mean),
        "sd": float(sd),
        "sem": float(sem),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def normalize_seed42(data: dict) -> dict:
    p0 = data["tight_p0"]
    p0_final = p0["final_state"]
    strains = {}
    for strain in STRAINS:
        result = data["strains"][strain]
        strains[strain] = {
            "B_fixed_GPa": float(result["fixed"]["B_GPa"]),
            "B_relaxed_GPa": float(result["relaxed"]["B_GPa"]),
            "G_fixed_GPa": float(result["fixed"]["G_GPa"]),
            "G_relaxed_GPa": float(result["relaxed"]["G_GPa"]),
            "delta_G_percent": float(result["delta_G_percent"]),
            "B_over_G_fixed": float(result["fixed"]["B_over_G"]),
            "B_over_G_relaxed": float(result["relaxed"]["B_over_G"]),
            "poisson_fixed": float(result["fixed"]["poisson_ratio"]),
            "poisson_relaxed": float(result["relaxed"]["poisson_ratio"]),
            "max_unloading_abs_delta_energy_meV_per_atom": float(
                result["max_unloading_abs_delta_energy_meV_per_atom"]
            ),
            "max_unloading_displacement_A": float(
                result["max_unloading_displacement_A"]
            ),
            "lbfgs_steps": result.get("lbfgs_steps", {}),
        }
    return {
        "seed": 42,
        "source": "results/convergence_check.json",
        "p0_density_g_cm3": float(p0_final["density_g_cm3"]),
        "p0_residual_stress_GPa": float(p0_final["max_abs_stress_GPa"]),
        "p0_pressure_GPa": float(p0_final.get("pressure_GPa", 0.0)),
        "p0_steps": p0.get("steps_taken"),
        "p0_converged": p0.get("converged"),
        "p0_fmax_eV_per_A": float(p0_final["fmax_eV_per_A"]),
        "quench_rate_K_per_s": 6.8e14,
        "strains": strains,
    }


def normalize_replica(data: dict) -> dict:
    seed = int(data["seed"])
    p0 = data["p0"]
    p0_final = p0["final_state"]
    strains = {}
    for strain in STRAINS:
        result = data["strains"][strain]
        strains[strain] = {
            "B_fixed_GPa": float(result["fixed"]["B_GPa"]),
            "B_relaxed_GPa": float(result["relaxed"]["B_GPa"]),
            "G_fixed_GPa": float(result["fixed"]["G_GPa"]),
            "G_relaxed_GPa": float(result["relaxed"]["G_GPa"]),
            "delta_G_percent": float(result["delta_G_percent"]),
            "B_over_G_fixed": float(result["fixed"]["B_over_G"]),
            "B_over_G_relaxed": float(result["relaxed"]["B_over_G"]),
            "poisson_fixed": float(result["fixed"]["poisson_ratio"]),
            "poisson_relaxed": float(result["relaxed"]["poisson_ratio"]),
            "max_unloading_abs_delta_energy_meV_per_atom": float(
                result["max_unloading_abs_delta_energy_meV_per_atom"]
            ),
            "max_unloading_displacement_A": float(
                result["max_unloading_displacement_A"]
            ),
            "lbfgs_steps": result.get("lbfgs_steps", {}),
        }
    quench = data.get("quench", {})
    return {
        "seed": seed,
        "source": f"results/seed_{seed}_elastic.json",
        "p0_density_g_cm3": float(p0_final["density_g_cm3"]),
        "p0_residual_stress_GPa": float(p0_final["max_abs_stress_GPa"]),
        "p0_pressure_GPa": float(p0_final.get("pressure_GPa", 0.0)),
        "p0_steps": p0.get("steps_taken"),
        "p0_converged": p0.get("converged"),
        "p0_fmax_eV_per_A": float(p0_final["fmax_eV_per_A"]),
        "quench_rate_K_per_s": float(
            quench.get("protocol", {}).get("quench_rate_K_per_s", 6.8e14)
        ),
        "strains": strains,
    }


def collect(seeds: list[int]) -> tuple[list[dict], list[int]]:
    replicas = []
    missing = []
    for seed in seeds:
        path = input_path(seed)
        if not path.exists():
            missing.append(seed)
            continue
        data = load_json(path)
        replicas.append(normalize_seed42(data) if seed == 42 else normalize_replica(data))
    return replicas, missing


def build_statistics(replicas: list[dict]) -> dict:
    out = {
        "n": len(replicas),
        "seeds": [replica["seed"] for replica in replicas],
        "density_g_cm3": stats([replica["p0_density_g_cm3"] for replica in replicas]),
        "residual_stress_GPa": stats(
            [replica["p0_residual_stress_GPa"] for replica in replicas]
        ),
        "strains": {},
    }
    quantities = [
        "B_fixed_GPa",
        "B_relaxed_GPa",
        "G_fixed_GPa",
        "G_relaxed_GPa",
        "delta_G_percent",
        "B_over_G_fixed",
        "B_over_G_relaxed",
        "poisson_fixed",
        "poisson_relaxed",
        "max_unloading_abs_delta_energy_meV_per_atom",
    ]
    for strain in STRAINS:
        out["strains"][strain] = {
            quantity: stats([replica["strains"][strain][quantity] for replica in replicas])
            for quantity in quantities
        }
    return out


def fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def write_report(payload: dict, path: Path) -> None:
    replicas = payload["replicas"]
    statistics_payload = payload["statistics"]
    stz_flags = payload["stz_flags"]
    lines = []
    lines.append("# Cu-Zr-Al glass replica ensemble")
    lines.append("")
    lines.append(f"**Replicas in this report:** {len(replicas)}")
    lines.append("")
    lines.append(
        "**Scope:** tightened-protocol pilot ensemble of one seed-42 glass plus "
        "independent seeds 43–46 (this report includes the seeds listed above). "
        "This is not a replication of arXiv:2611.34156; there is no experimental "
        "comparison and no causal claim about that work."
    )
    lines.append("")
    lines.append(
        "All replicas use the same 2,500-step quench schedule and the tightened "
        "protocol: p0 `fmax <= 0.001 eV/Å` (seed-42 cap 400; replica cap 1000) "
        "and strained/unloaded boxes `fmax <= 0.001 eV/Å` (max 300 steps), "
        "strain 0.001/0.002/0.005, 6 CPU threads, `float64`."
    )
    lines.append("")
    lines.append("## Replica provenance")
    lines.append("")
    lines.append(
        "| Seed | p0 density (g/cm³) | residual stress (GPa) | p0 steps | p0 fmax (eV/Å) | quench rate (K/s) |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for replica in replicas:
        lines.append(
            f"| {replica['seed']} | {fmt(replica['p0_density_g_cm3'], 4)} | "
            f"{fmt(replica['p0_residual_stress_GPa'], 4)} | "
            f"{replica['p0_steps']} | {fmt(replica['p0_fmax_eV_per_A'], 6)} | "
            f"{replica['quench_rate_K_per_s']:.1e} |"
        )
    lines.append("")
    lines.append("## Per-replica moduli")
    lines.append("")
    for strain in STRAINS:
        lines.append(f"### ε = {strain}")
        lines.append("")
        lines.append(
            "| Seed | B fix | B rel | G fix | G rel | ΔG (%) | B/G fix | B/G rel | ν fix | ν rel | max abs ΔE (meV/atom) |"
        )
        lines.append(
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        for replica in replicas:
            result = replica["strains"][strain]
            lines.append(
                f"| {replica['seed']} | {fmt(result['B_fixed_GPa'])} | "
                f"{fmt(result['B_relaxed_GPa'])} | {fmt(result['G_fixed_GPa'])} | "
                f"{fmt(result['G_relaxed_GPa'])} | "
                f"{fmt(result['delta_G_percent'], 2)} | "
                f"{fmt(result['B_over_G_fixed'], 3)} | "
                f"{fmt(result['B_over_G_relaxed'], 3)} | "
                f"{fmt(result['poisson_fixed'], 3)} | "
                f"{fmt(result['poisson_relaxed'], 3)} | "
                f"{fmt(result['max_unloading_abs_delta_energy_meV_per_atom'], 5)} |"
            )
        lines.append("")
    lines.append(f"## Ensemble statistics (n = {len(replicas)})")
    lines.append("")
    lines.append(
        f"| Quantity | Mean | SD | SEM | Min | Max |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for label, key in (
        ("p0 density (g/cm³)", "density_g_cm3"),
        ("p0 residual stress (GPa)", "residual_stress_GPa"),
    ):
        record = statistics_payload[key]
        lines.append(
            f"| {label} | {fmt(record['mean'], 4)} | {fmt(record['sd'], 4)} | "
            f"{fmt(record['sem'], 4)} | {fmt(record['min'], 4)} | "
            f"{fmt(record['max'], 4)} |"
        )
    lines.append("")
    for strain in STRAINS:
        lines.append(f"### ε = {strain}")
        lines.append("")
        lines.append("| Quantity | Mean | SD | SEM |")
        lines.append("|---|---:|---:|---:|")
        for label, key, digits in (
            ("B fixed (GPa)", "B_fixed_GPa", 3),
            ("B relaxed (GPa)", "B_relaxed_GPa", 3),
            ("G fixed (GPa)", "G_fixed_GPa", 3),
            ("G relaxed (GPa)", "G_relaxed_GPa", 3),
            ("ΔG (%)", "delta_G_percent", 2),
            ("B/G fixed", "B_over_G_fixed", 3),
            ("B/G relaxed", "B_over_G_relaxed", 3),
            ("ν fixed", "poisson_fixed", 3),
            ("ν relaxed", "poisson_relaxed", 3),
            ("mean max |ΔE| (meV/atom)", "max_unloading_abs_delta_energy_meV_per_atom", 5),
        ):
            record = statistics_payload["strains"][strain][key]
            lines.append(
                f"| {label} | {fmt(record['mean'], digits)} | "
                f"{fmt(record['sd'], digits)} | {fmt(record['sem'], digits)} |"
            )
        lines.append("")
    lines.append("## STZ / unloading flag")
    lines.append("")
    if stz_flags:
        lines.append(
            f"**Flagged replicas:** {len(stz_flags)} case(s) exceeded the "
            f"`|ΔE_return| > {STZ_THRESHOLD_MEV_PER_ATOM} meV/atom` check."
        )
        lines.append("")
        lines.append("| Seed | Strain | max abs ΔE (meV/atom) |")
        lines.append("|---:|---:|---:|")
        for flag in stz_flags:
            lines.append(
                f"| {flag['seed']} | {flag['strain']} | "
                f"{fmt(flag['max_unloading_abs_delta_energy_meV_per_atom'], 5)} |"
            )
    else:
        lines.append(
            f"No replica exceeded the `|ΔE_return| > {STZ_THRESHOLD_MEV_PER_ATOM} "
            "meV/atom` flag at any strain."
        )
    lines.append("")
    global_max = payload["global_max_unloading"]
    lines.append(
        f"The per-replica column is each replica's maximum unloading error; the "
        f"statistics row labeled `mean max |ΔE|` is the mean of those per-replica "
        f"maxima. The global maximum is "
        f"**{fmt(global_max['value'], 6)} meV/atom** "
        f"(seed {global_max['seed']}, ε = {global_max['strain']})."
    )
    lines.append("")
    lines.append(
        f"The 5-replica mean G_relaxed gap from ε=0.002 to ε=0.005 is "
        f"**{fmt(payload['mean_gap_0.002_to_0.005_GPa'], 4)} GPa**; the direct "
        "seed-42 0.001-vs-0.005 comparison is 0.234 GPa."
    )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- Seed 42 is the tightened `results/convergence_check.json`; seeds 43–46 "
        "are `results/seed_<S>_elastic.json`."
    )
    lines.append(
        "- Replica p0 used a 1000-step cap. Seed 43 required 617 steps; its "
        "initial 400-step attempt hit 0.234 GPa and was discarded. The fmax "
        "target remained 0.001 eV/Å."
    )
    lines.append(
        "- All values are single 108-atom glasses with one quench history each; "
        "the SD/SEM reflect replica-to-replica variation, not experimental "
        "uncertainty."
    )
    lines.append(
        "- The relaxed moduli are local fixed-cell LBFGS minima at the stated "
        "strain amplitudes; they are not a global search or a finite-temperature "
        "elastic constant."
    )
    lines.append(
        "- No experimental comparison and no causal claim about "
        "arXiv:2611.34156."
    )
    lines.append("")
    lines.append("**STOP.**")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT).as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--output", default="results/ensemble_5replicas.json")
    parser.add_argument("--report", default="ENSEMBLE_REPORT.md")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    seeds = list(dict.fromkeys(args.seeds))
    replicas, missing = collect(seeds)
    print(f"available seeds: {[replica['seed'] for replica in replicas]}")
    print(f"missing seeds: {missing}")
    if args.check:
        print("check only: no outputs written")
        return
    if missing and not args.allow_partial:
        raise SystemExit(
            "missing replica inputs: "
            + ", ".join(str(seed) for seed in missing)
            + " (use --allow-partial only for a deliberate interim check)"
        )
    if not replicas:
        raise SystemExit("no replica inputs available")

    statistics_payload = build_statistics(replicas)
    stz_flags = []
    for replica in replicas:
        for strain in STRAINS:
            delta_e = replica["strains"][strain][
                "max_unloading_abs_delta_energy_meV_per_atom"
            ]
            if delta_e > STZ_THRESHOLD_MEV_PER_ATOM:
                stz_flags.append(
                    {
                        "seed": replica["seed"],
                        "strain": strain,
                        "max_unloading_abs_delta_energy_meV_per_atom": float(delta_e),
                    }
                )

    global_max = {
        "seed": replicas[0]["seed"],
        "strain": STRAINS[0],
        "value": 0.0,
    }
    for replica in replicas:
        for strain in STRAINS:
            delta_e = float(
                replica["strains"][strain][
                    "max_unloading_abs_delta_energy_meV_per_atom"
                ]
            )
            if delta_e > global_max["value"]:
                global_max = {
                    "seed": replica["seed"],
                    "strain": strain,
                    "value": delta_e,
                }
    mean_gap = float(
        statistics_payload["strains"]["0.002"]["G_relaxed_GPa"]["mean"]
        - statistics_payload["strains"]["0.005"]["G_relaxed_GPa"]["mean"]
    )

    payload = {
        "scope": (
            "tightened-protocol multi-replica Cu-Zr-Al glass ensemble; "
            "no experimental comparison and no causal claim about arXiv:2611.34156"
        ),
        "protocol": {
            "quench_steps": 2500,
            "timestep_fs": 2.0,
            "strains": STRAINS,
            "fmax_eV_per_A": 0.001,
            "box_max_steps": 300,
            "p0_max_steps": {"seed42": 400, "replicas": 1000},
            "threads": 6,
            "dtype": "float64",
        },
        "replicas": replicas,
        "statistics": statistics_payload,
        "stz_flags": stz_flags,
        "stz_threshold_meV_per_atom": STZ_THRESHOLD_MEV_PER_ATOM,
        "global_max_unloading": global_max,
        "mean_gap_0.002_to_0.005_GPa": mean_gap,
        "artifacts": {
            "seed42": "results/convergence_check.json",
            "seeds43_46": "results/seed_<S>_elastic.json",
            "ensemble_json": args.output,
            "ensemble_report": args.report,
        },
    }
    save_json(REPO_ROOT / args.output, payload)
    write_report(payload, REPO_ROOT / args.report)
    print(
        f"n={len(replicas)} stz_flags={len(stz_flags)} "
        f"density={statistics_payload['density_g_cm3']['mean']:.4f} "
        f"stress={statistics_payload['residual_stress_GPa']['mean']:.4f}"
    )
    for strain in STRAINS:
        g = statistics_payload["strains"][strain]["G_relaxed_GPa"]
        print(
            f"eps={strain} G_relaxed={g['mean']:.3f}+/-{g['sd']:.3f} "
            f"(SEM {g['sem']:.3f})"
        )


if __name__ == "__main__":
    main()
