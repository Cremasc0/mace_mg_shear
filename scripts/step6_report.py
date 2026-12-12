"""Write the concise Step 6 pilot report from results/pilot_results.json."""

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

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def f(value: float, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}"


def main() -> None:
    payload = load_json(REPO_ROOT / "results/pilot_results.json")
    step3 = payload["step3_quench"]
    p0 = payload["step4_p0"]
    rdf = payload["non_crystallinity"]
    elastic = payload["elastic"]["results"]
    strains = payload["elastic"]["strain_values"]
    capped = payload["elastic"]["capped_boxes"]

    protocol = step3["protocol"]
    p0_final = p0["final_state"]
    rdf_data = rdf["rdf"]
    nn = rdf["nearest_neighbor"]

    r002 = elastic["0.002"]
    r005 = elastic["0.005"]

    all_boxes = []
    for strain in strains:
        result = elastic[f"{strain:.3f}"]
        for kind in ("relaxed", "unload"):
            all_boxes.extend(result["boxes"][kind].values())
    max_final_fmax = max(record["final_fmax_eV_per_A"] for record in all_boxes)
    n_boxes = len(all_boxes)

    stage_sum = (
        step3["wall_seconds"]
        + p0["wall_seconds"]
        + payload["elastic"]["total_elastic_wall_seconds"]
    )

    lines: list[str] = []
    lines.append("# Pilot report — Cu-Zr-Al glass stiffness under strain relaxation")
    lines.append("")
    lines.append(
        "**Scope:** feasibility and effect-size pilot with `mace-omat-0-medium` "
        "(CPU, `float64`, 6 threads). This is **not** a replication of "
        "arXiv:2611.34156, and it makes **no experimental comparison** and "
        "**no causal claim** about that work."
    )
    lines.append("")
    lines.append("## Headline")
    lines.append("")
    lines.append(
        f"At ε = 0.002, relaxing atomic positions lowers the shear modulus from "
        f"**{f(r002['fixed']['G_GPa'], 2)} GPa to {f(r002['relaxed']['G_GPa'], 2)} GPa** "
        f"(**{f(r002['delta_G_percent'], 2)}%**), while B changes from "
        f"{f(r002['fixed']['B_GPa'], 2)} to {f(r002['relaxed']['B_GPa'], 2)} GPa "
        f"(**{f(r002['delta_B_percent'], 2)}%**)."
    )
    lines.append("")
    lines.append(
        f"At ε = 0.005, G falls from **{f(r005['fixed']['G_GPa'], 2)} to "
        f"{f(r005['relaxed']['G_GPa'], 2)} GPa** (**{f(r005['delta_G_percent'], 2)}%**), "
        f"while B changes from {f(r005['fixed']['B_GPa'], 2)} to "
        f"{f(r005['relaxed']['B_GPa'], 2)} GPa (**{f(r005['delta_B_percent'], 2)}%**)."
    )
    lines.append("")
    lines.append(
        "The effect is therefore large and predominantly shear-like: atomic "
        "relaxation at fixed cell reduces G much more strongly than B. The "
        "unloading returns are small (≤0.0006 meV/atom and ≤0.021 Å), so this "
        "pilot finds no irreversible plastic signature at these two small "
        "strains. These are single-glass, single-quench results."
    )
    lines.append("")
    lines.append(
        "The pilot uses one 108-atom Cu46.3Zr46.3Al7.4 glass, starting from "
        "`data/step2_after_md.extxyz` at 7.0 g/cm³. The 2,500-step quench is "
        "intentionally fast (6.8e14 K/s); it is a pilot schedule, not an "
        "experimentally representative cooling rate."
    )
    lines.append("")
    lines.append("## Quench and zero-pressure state")
    lines.append("")
    lines.append("| Stage | Steps | Simulated time | Temperature | Wall time (s) |")
    lines.append("|---|---:|---:|---:|---:|")
    phase_labels = {
        "melt": "Melt",
        "quench": "Linear quench",
        "equil": "300 K equilibration",
    }
    for phase in ("melt", "quench", "equil"):
        rec = step3["phases"][phase]
        mean_temperature = rec["mean_temperature_K"]
        if phase == "melt":
            temperature = (
                f"{f(protocol['melt_temperature_K'], 0)} K setpoint "
                f"(mean {f(mean_temperature, 0)} K)"
            )
        elif phase == "quench":
            temperature = (
                f"{f(protocol['quench_start_temperature_K'], 0)}→"
                f"{f(protocol['quench_end_temperature_K'], 0)} K setpoint "
                f"(mean {f(mean_temperature, 0)} K)"
            )
        else:
            temperature = f"300 K setpoint (mean {f(mean_temperature, 0)} K)"
        lines.append(
            f"| {phase_labels[phase]} | {rec['steps']} | "
            f"{f(rec['simulated_ps'], 2)} ps | {temperature} | "
            f"{f(rec['seconds'], 2)} |"
        )
    lines.append(
        f"| **Total** | **{protocol['total_steps']}** | "
        f"**{f(protocol['total_simulated_ps'], 2)} ps** | — | "
        f"**{f(step3['wall_seconds'], 2)}** |"
    )
    lines.append("")
    lines.append(
        f"- Timestep **{f(protocol['timestep_fs'], 1)} fs**; Langevin NVT; "
        f"friction **{f(protocol['friction_per_fs'], 2)} fs⁻¹**; velocity and MD "
        "seeds 45/46."
    )
    lines.append(
        f"- Quench rate: **{protocol['quench_rate_K_per_s']:.3e} K/s** nominal "
        "(6.8e14 K/s). The 1,250-step ramp decrements by 1.36 K per step; its "
        "last setpoint is 301.36 K, followed by the 500-step 300 K hold."
    )
    lines.append(
        f"- Density after quench: **{f(step3['final_state']['density_g_cm3'], 4)} g/cm³**; "
        f"after p0 relaxation: **{f(p0_final['density_g_cm3'], 4)} g/cm³**."
    )
    lines.append(
        f"- p0 relaxation: `FrechetCellFilter` + LBFGS, **{p0['steps_taken']} steps**, "
        f"converged = {p0['converged']}, "
        f"fmax = {f(p0['final_state']['fmax_eV_per_A'], 5)} eV/Å, "
        f"wall = {f(p0['wall_seconds'], 2)} s."
    )
    lines.append(
        f"- Maximum residual stress component: **{f(p0_final['max_abs_stress_GPa'], 4)} GPa** "
        f"(target < 0.05 GPa); pressure = {f(p0_final['pressure_GPa'], 4)} GPa."
    )
    lines.append("")
    lines.append("## Non-crystallinity check on `glass_p0.extxyz`")
    lines.append("")
    lines.append("| Check | Result |")
    lines.append("|---|---:|")
    lines.append(
        f"| First RDF peak | r = {f(rdf_data['first_peak_r_A'], 3)} Å, "
        f"g = {f(rdf_data['first_peak_g'], 2)} |"
    )
    fwhm = rdf_data["first_peak_fwhm_A"]
    fwhm_text = "not resolved" if fwhm is None else f"{f(fwhm, 3)} Å"
    lines.append(f"| First-peak FWHM | {fwhm_text} |")
    second_peak = "not resolved"
    if rdf_data["second_peak_r_A"] is not None:
        second_peak = (
            f"r = {f(rdf_data['second_peak_r_A'], 3)} Å, "
            f"g = {f(rdf_data['second_peak_g'], 2)}"
        )
    lines.append(f"| Second RDF peak | {second_peak} |")
    lines.append(
        f"| Max g(r) beyond 5 Å | {f(rdf_data['max_g_beyond_5A'], 3)} |"
    )
    lines.append(
        f"| Strong peaks beyond 5 Å | {len(rdf_data['sharp_peak_positions_beyond_5A'])} |"
    )
    lines.append(f"| Nearest-neighbour cutoff | {f(nn['cutoff_A'], 3)} Å |")
    lines.append(
        f"| Mean coordination | {f(nn['mean_coordination'], 2)} ± "
        f"{f(nn['std_coordination'], 2)} |"
    )
    lines.append(
        f"| Mean nearest-neighbour distance | {f(nn['mean_nearest_distance_A'], 3)} Å |"
    )
    lines.append("")
    lines.append(
        "The all-atom RDF is broad (first-peak FWHM 0.516 Å), lacks strong "
        "peaks beyond 5 Å, and gives a mean coordination of 12.17, consistent "
        "with an amorphous structure. The strong-peak criterion is g ≥ 1.5 and "
        "prominence ≥ 0.25 beyond 5 Å; the observed maximum is g = 1.409. This "
        "is a structural check, not a full diffraction or crystallinity proof."
    )
    lines.append("")
    lines.append("## Elastic moduli: fixed-atom vs relaxed-atom")
    lines.append("")
    lines.append(
        "Fixed-atom (affine) boxes scale the cell and fractional coordinates "
        "and read the stress immediately. Relaxed-atom (non-affine) boxes relax "
        "atomic positions at fixed cell before reading the stress. Moduli are "
        "Voigt-Reuss-Hill averages of the symmetrized 6×6 tensor."
    )
    lines.append("")
    header = "| Quantity |"
    separator = "|---|"
    for strain in strains:
        header += f" ε={strain:.3f} fixed | ε={strain:.3f} relaxed |"
        separator += "---:|---:|"
    lines.append(header)
    lines.append(separator)
    rows = [
        ("B (GPa)", "B_GPa"),
        ("G (GPa)", "G_GPa"),
        ("B/G", "B_over_G"),
        ("ν", "poisson_ratio"),
        ("E (GPa)", "Youngs_modulus_GPa"),
    ]
    for label, key in rows:
        row = f"| {label} |"
        for strain in strains:
            result = elastic[f"{strain:.3f}"]
            row += (
                f" {f(result['fixed'][key], 3)} | "
                f"{f(result['relaxed'][key], 3)} |"
            )
        lines.append(row)
    lines.append("")
    lines.append("| Strain ε | ΔG (%) | ΔB (%) |")
    lines.append("|---:|---:|---:|")
    for strain in strains:
        result = elastic[f"{strain:.3f}"]
        lines.append(
            f"| {strain:.3f} | {f(result['delta_G_percent'], 2)} | "
            f"{f(result['delta_B_percent'], 2)} |"
        )
    lines.append("")
    lines.append(
        "Negative ΔG/ΔB means the relaxed-atom modulus is lower than the "
        "fixed-atom value."
    )
    lines.append("")
    lines.append("### Strain linearity")
    lines.append("")
    lines.append(
        f"The fixed-atom response is effectively linear between the two "
        f"amplitudes: B changes by only "
        f"{f(abs(r005['fixed']['B_GPa'] - r002['fixed']['B_GPa']), 3)} GPa and "
        f"G by {f(abs(r005['fixed']['G_GPa'] - r002['fixed']['G_GPa']), 3)} GPa. "
        f"The relaxed response is not: G decreases by "
        f"{f(r002['relaxed']['G_GPa'] - r005['relaxed']['G_GPa'], 3)} GPa from "
        f"ε=0.002 to ε=0.005. The two amplitudes should therefore not be "
        "treated as a single linear modulus."
    )
    lines.append("")
    lines.append("### Selected tensor components (GPa)")
    lines.append("")
    lines.append(
        "| Strain ε | Method | C11 | C22 | C33 | C44 | C55 | C66 | Max asymmetry |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for strain in strains:
        result = elastic[f"{strain:.3f}"]
        for method in ("fixed", "relaxed"):
            c = result[f"C_{method}_raw_GPa"]
            diagonal = [float(c[i][i]) for i in range(6)]
            lines.append(
                f"| {strain:.3f} | {method} | "
                + " | ".join(f"{value:.2f}" for value in diagonal)
                + f" | {f(result[method]['max_asymmetry_GPa'], 3)} |"
            )
    lines.append("")
    lines.append(
        "Full raw and symmetrized 6×6 tensors are in "
        "`results/pilot_results.json`."
    )
    lines.append("")
    lines.append("## Unloading reversibility")
    lines.append("")
    lines.append(
        "For every relaxed-atom strained box, fractional coordinates were "
        "mapped back to the p0 cell, the atoms were re-relaxed, and the return "
        "energy and displacement were compared with the starting p0 glass."
    )
    lines.append("")
    lines.append(
        "| Strain ε | max abs ΔE_return (meV/atom) | max displacement (Å) | Relaxed boxes |"
    )
    lines.append("|---:|---:|---:|---:|")
    for strain in strains:
        result = elastic[f"{strain:.3f}"]
        lines.append(
            f"| {strain:.3f} | "
            f"{f(result['max_unloading_abs_delta_energy_meV_per_atom'], 4)} | "
            f"{f(result['max_unloading_displacement_A'], 4)} | "
            f"{len(result['boxes']['relaxed'])} |"
        )
    lines.append("")
    lines.append(
        "The return energies and displacements are small, consistent with "
        "reversible non-affine relaxation at these strains. This is not a "
        "general proof against STZ activity at larger strains or in other "
        "quench histories."
    )
    lines.append("")
    lines.append("## Wall-clock runtimes (exact measured values)")
    lines.append("")
    lines.append("| Stage | Wall time (s) | Wall time (h) |")
    lines.append("|---|---:|---:|")
    lines.append(
        f"| Quench (2,500 MD steps) | {f(step3['wall_seconds'], 2)} | "
        f"{f(step3['wall_seconds'] / 3600.0, 3)} |"
    )
    lines.append(
        f"| p0 cell+position relaxation | {f(p0['wall_seconds'], 2)} | "
        f"{f(p0['wall_seconds'] / 3600.0, 3)} |"
    )
    for strain in strains:
        result = elastic[f"{strain:.3f}"]
        runtime = result["wall_seconds"]
        lines.append(
            f"| ε={strain:.3f} fixed boxes | {f(runtime['fixed'], 2)} | "
            f"{f(runtime['fixed'] / 3600.0, 3)} |"
        )
        lines.append(
            f"| ε={strain:.3f} relaxed boxes | {f(runtime['relaxed'], 2)} | "
            f"{f(runtime['relaxed'] / 3600.0, 3)} |"
        )
        lines.append(
            f"| ε={strain:.3f} unloading boxes | {f(runtime['unload'], 2)} | "
            f"{f(runtime['unload'] / 3600.0, 3)} |"
        )
        lines.append(
            f"| ε={strain:.3f} combined | {f(runtime['total'], 2)} | "
            f"{f(runtime['total'] / 3600.0, 3)} |"
        )
    lines.append(
        f"| **Elastic+unloading total** | "
        f"**{f(payload['elastic']['total_elastic_wall_seconds'], 2)}** | "
        f"**{f(payload['elastic']['total_elastic_wall_seconds'] / 3600.0, 3)}** |"
    )
    lines.append(
        f"| **Sum of measured stages** | **{f(stage_sum, 2)}** | "
        f"**{f(stage_sum / 3600.0, 3)}** |"
    )
    lines.append("")
    lines.append("## Box convergence and caveats")
    lines.append("")
    lines.append(
        "All relaxed and unloaded boxes used LBFGS with a 200-step cap and "
        "`fmax <= 0.005 eV/Å`; the initial p0 relaxation used a 500-step cap."
    )
    lines.append("")
    if capped:
        lines.append(
            f"**Step-cap hits:** {len(capped)} box(es) reached 200 steps without "
            "meeting the target; details are in `results/pilot_results.json`."
        )
        lines.append("")
        lines.append("| Strain | Box | Steps | Final fmax (eV/Å) |")
        lines.append("|---:|---|---:|---:|")
        for item in capped:
            lines.append(
                f"| {item['strain']:.3f} | {item['box']} | {item['steps']} | "
                f"{f(item['final_fmax_eV_per_A'], 5)} |"
            )
    else:
        lines.append(
            f"No box hit its LBFGS step cap; all {n_boxes} relaxed/unloaded "
            f"boxes converged, with maximum final fmax = "
            f"{f(max_final_fmax, 5)} eV/Å."
        )
    lines.append("")
    max_asymmetry = max(
        elastic[f"{strain:.3f}"]["fixed"]["max_asymmetry_GPa"] for strain in strains
    )
    max_asymmetry = max(
        max_asymmetry,
        max(
            elastic[f"{strain:.3f}"]["relaxed"]["max_asymmetry_GPa"]
            for strain in strains
        ),
    )
    lines.append(
        f"The largest raw-tensor asymmetry after central differences is "
        f"{f(max_asymmetry, 3)} GPa; the reported moduli use the symmetrized "
        "tensor."
    )
    lines.append("")
    lines.append("Limitations of this pilot:")
    lines.append("")
    lines.append(
        "- One 108-atom glass, one quench history, and one p0 configuration; "
        "there is no ensemble or composition average, so the numerical effect "
        "sizes are not population estimates."
    )
    lines.append(
        "- The 6.8e14 K/s quench is far faster than laboratory cooling and is "
        "not a replication of any literature protocol."
    )
    lines.append(
        "- The finite-difference amplitudes 0.002 and 0.005 probe a secant "
        "stiffness, not the infinitesimal elastic limit; the relaxed values "
        "include local non-affine atomic relaxation at fixed cell."
    )
    lines.append(
        "- The fixed-vs-relaxed comparison is a controlled definitional "
        "comparison on the same glass; it does not identify a microscopic "
        "mechanism or make a causal claim about arXiv:2611.34156."
    )
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append(
        "- [`data/structures/glass_quenched.extxyz`](data/structures/glass_quenched.extxyz) "
        "— quenched glass checkpoint."
    )
    lines.append(
        "- [`data/structures/glass_p0.extxyz`](data/structures/glass_p0.extxyz) "
        "— zero-pressure glass checkpoint."
    )
    lines.append(
        "- [`results/pilot_results.json`](results/pilot_results.json) — full "
        "tensors, per-box results, and runtimes."
    )
    lines.append(
        "- [`results/glass_p0_rdf.csv`](results/glass_p0_rdf.csv), "
        "[`results/glass_p0_rdf.png`](results/glass_p0_rdf.png) — RDF."
    )
    lines.append(
        "- [`results/glass_p0_nearest_neighbor.csv`](results/glass_p0_nearest_neighbor.csv) "
        "— per-atom NN summary."
    )
    lines.append(
        "- [`results/elastic_work/`](results/elastic_work/) — per-box checkpoints."
    )
    lines.append("")
    lines.append(
        "**STOP.** This pilot does not compare with experiment and does not "
        "claim a root cause for arXiv:2611.34156."
    )
    lines.append("")

    report_path = REPO_ROOT / "PILOT_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {report_path.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
