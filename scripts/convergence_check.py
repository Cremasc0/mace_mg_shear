"""Tight-tolerance strain-convergence check on the saved seed-42 glass.

No new MD is run.  Starting from data/structures/glass_p0.extxyz, this script:
  1. tightens the p0 cell+positions with FrechetCellFilter + LBFGS
     (fmax <= 0.001 eV/A, max 400 steps)
  2. computes fixed-atom and relaxed-atom 6x6 elastic tensors at
     strain = 0.001, 0.002, 0.005 with LBFGS fmax <= 0.001 eV/A (max 300)
  3. performs the unloading/return check for every relaxed strained box
  4. writes results/convergence_check.json and CONVERGENCE_CHECK.md

Per-box checkpoints live in results/convergence_work/ and
data/structures/convergence/ so an interrupted sweep resumes.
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
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.optimize import LBFGS

# Reuse the established cell-deformation / VRH / stress helpers.  Importing
# step4_elastic does not load the MACE checkpoint (the model is loaded in main).
from step4_elastic import (
    MODE_NAMES,
    MODES,
    SIGNS,
    clean_copy,
    deformed_atoms,
    fmax_from_forces,
    load_json,
    save_json,
    stress_gpa,
    vrh_moduli,
)

torch.set_num_threads(6)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_LABEL = "mace-omat-0-medium"
MODEL_KEY = "medium-omat-0"
AMU_G = 1.66053906660e-24
N_ATOMS = 108


def density_g_cm3(atoms: Atoms) -> float:
    return float(np.sum(atoms.get_masses()) * AMU_G * 1.0e24 / atoms.get_volume())


def box_id(strain: float, kind: str, mode_index: int, sign_label: str) -> str:
    return f"eps_{strain:.3f}_{kind}_m{mode_index}_{sign_label}"


def tighten_p0(calc, force: bool = False) -> dict:
    input_path = REPO_ROOT / "data/structures/glass_p0.extxyz"
    output_path = REPO_ROOT / "data/structures/glass_p0_tight.extxyz"
    summary_path = REPO_ROOT / "results/convergence_p0_summary.json"
    if output_path.exists() and summary_path.exists() and not force:
        print(f"tight p0 checkpoint exists: {output_path.relative_to(REPO_ROOT).as_posix()}")
        return load_json(summary_path)

    if not input_path.exists():
        raise FileNotFoundError(input_path.relative_to(REPO_ROOT).as_posix())
    atoms = read(input_path)
    atoms.pbc = True
    if len(atoms) != N_ATOMS:
        raise ValueError(f"expected {N_ATOMS} atoms, got {len(atoms)}")
    calc.reset()
    atoms.calc = calc

    initial_energy = float(atoms.get_potential_energy())
    initial_fmax = fmax_from_forces(atoms.get_forces())
    initial_stress = stress_gpa(atoms)

    filter_obj = FrechetCellFilter(atoms)
    optimizer = LBFGS(filter_obj, logfile=None, maxstep=0.2)
    start = time.perf_counter()
    converged = bool(optimizer.run(fmax=0.001, steps=400))
    wall_seconds = time.perf_counter() - start
    steps = int(optimizer.get_number_of_steps())

    final_energy = float(atoms.get_potential_energy())
    final_fmax = fmax_from_forces(atoms.get_forces())
    final_stress = stress_gpa(atoms)
    max_abs_stress = float(np.max(np.abs(final_stress)))
    pressure = float(-np.trace(
        np.array(
            [
                [final_stress[0], final_stress[5], final_stress[4]],
                [final_stress[5], final_stress[1], final_stress[3]],
                [final_stress[4], final_stress[3], final_stress[2]],
            ]
        )
    ) / 3.0)

    tight = clean_copy(atoms)
    tight.info["density_g_cm3"] = density_g_cm3(atoms)
    tight.info["max_abs_stress_GPa"] = max_abs_stress
    tight.info["pressure_GPa"] = pressure
    write(output_path, tight, format="extxyz")

    summary = {
        "step": "convergence-p0",
        "input_structure": "data/structures/glass_p0.extxyz",
        "output_structure": output_path.relative_to(REPO_ROOT).as_posix(),
        "method": "FrechetCellFilter + LBFGS",
        "fmax_target_eV_per_A": 0.001,
        "max_steps": 400,
        "steps_taken": steps,
        "converged": converged,
        "cap_hit": bool(steps >= 400 and not converged),
        "wall_seconds": wall_seconds,
        "initial_state": {
            "potential_energy_eV": initial_energy,
            "fmax_eV_per_A": initial_fmax,
            "max_abs_stress_GPa": float(np.max(np.abs(initial_stress))),
        },
        "final_state": {
            "potential_energy_eV": final_energy,
            "fmax_eV_per_A": final_fmax,
            "stress_voigt_GPa": final_stress.tolist(),
            "max_abs_stress_GPa": max_abs_stress,
            "pressure_GPa": pressure,
            "residual_stress_ok": bool(max_abs_stress < 0.05),
            "density_g_cm3": density_g_cm3(atoms),
            "volume_A3": float(atoms.get_volume()),
            "lattice_A": atoms.cell.array.tolist(),
        },
    }
    save_json(summary_path, summary)
    print(
        f"tight p0: steps={steps} converged={converged} "
        f"fmax={final_fmax:.6f} max|stress|={max_abs_stress:.6f} GPa "
        f"density={summary['final_state']['density_g_cm3']:.6f} "
        f"wall={wall_seconds:.2f} s",
        flush=True,
    )
    return summary


def evaluate_fixed(
    calc,
    atoms0: Atoms,
    basis: np.ndarray,
    strain: float,
    mode_index: int,
    sign_label: str,
    sign: float,
    work_dir: Path,
) -> dict:
    path = work_dir / f"{box_id(strain, 'fixed', mode_index, sign_label)}.json"
    if path.exists():
        return load_json(path)
    box = deformed_atoms(atoms0, basis, sign * strain)
    calc.reset()
    box.calc = calc
    start = time.perf_counter()
    stress = stress_gpa(box)
    energy = float(box.get_potential_energy())
    forces = box.get_forces()
    wall_seconds = time.perf_counter() - start
    record = {
        "kind": "fixed",
        "strain": strain,
        "mode": MODE_NAMES[mode_index],
        "mode_index": mode_index,
        "sign": sign_label,
        "signed_strain": sign * strain,
        "stress_voigt_GPa": stress.tolist(),
        "potential_energy_eV": energy,
        "fmax_eV_per_A": fmax_from_forces(forces),
        "wall_seconds": wall_seconds,
    }
    save_json(path, record)
    return record


def evaluate_relaxed(
    calc,
    atoms0: Atoms,
    basis: np.ndarray,
    strain: float,
    mode_index: int,
    sign_label: str,
    sign: float,
    work_dir: Path,
    structure_dir: Path,
    fmax_target: float,
    max_steps: int,
) -> tuple[dict, Atoms]:
    path = work_dir / f"{box_id(strain, 'relaxed', mode_index, sign_label)}.json"
    structure_path = structure_dir / f"{box_id(strain, 'relaxed', mode_index, sign_label)}.extxyz"
    if path.exists() and structure_path.exists():
        return load_json(path), read(structure_path)

    box = deformed_atoms(atoms0, basis, sign * strain)
    calc.reset()
    box.calc = calc
    optimizer = LBFGS(box, logfile=None, maxstep=0.2)
    start = time.perf_counter()
    converged = bool(optimizer.run(fmax=fmax_target, steps=max_steps))
    wall_seconds = time.perf_counter() - start
    steps = int(optimizer.get_number_of_steps())
    stress = stress_gpa(box)
    energy = float(box.get_potential_energy())
    final_fmax = fmax_from_forces(box.get_forces())
    relaxed = clean_copy(box)
    structure_path.parent.mkdir(parents=True, exist_ok=True)
    write(structure_path, relaxed, format="extxyz")
    record = {
        "kind": "relaxed",
        "strain": strain,
        "mode": MODE_NAMES[mode_index],
        "mode_index": mode_index,
        "sign": sign_label,
        "signed_strain": sign * strain,
        "fmax_target_eV_per_A": fmax_target,
        "max_steps": max_steps,
        "steps_taken": steps,
        "converged": converged,
        "cap_hit": bool(steps >= max_steps and not converged),
        "final_fmax_eV_per_A": final_fmax,
        "stress_voigt_GPa": stress.tolist(),
        "potential_energy_eV": energy,
        "wall_seconds": wall_seconds,
        "structure": structure_path.relative_to(REPO_ROOT).as_posix(),
    }
    save_json(path, record)
    return record, relaxed


def evaluate_unload(
    calc,
    atoms0: Atoms,
    relaxed_atoms: Atoms,
    strain: float,
    mode_index: int,
    sign_label: str,
    work_dir: Path,
    structure_dir: Path,
    energy0: float,
    fmax_target: float,
    max_steps: int,
) -> dict:
    path = work_dir / f"{box_id(strain, 'unload', mode_index, sign_label)}.json"
    if path.exists():
        return load_json(path)
    cell0 = atoms0.cell.array
    fractional = relaxed_atoms.get_scaled_positions(wrap=False)
    positions = fractional @ cell0
    box = Atoms(
        symbols=atoms0.get_chemical_symbols(),
        positions=positions,
        cell=cell0.copy(),
        pbc=True,
    )
    calc.reset()
    box.calc = calc
    optimizer = LBFGS(box, logfile=None, maxstep=0.2)
    start = time.perf_counter()
    converged = bool(optimizer.run(fmax=fmax_target, steps=max_steps))
    wall_seconds = time.perf_counter() - start
    steps = int(optimizer.get_number_of_steps())
    energy = float(box.get_potential_energy())
    final_fmax = fmax_from_forces(box.get_forces())
    stress = stress_gpa(box)

    delta_fractional = (box.positions - atoms0.positions) @ np.linalg.inv(cell0)
    delta_fractional -= np.round(delta_fractional)
    displacement = np.linalg.norm(delta_fractional @ cell0, axis=1)
    delta_energy = (energy - energy0) / len(atoms0) * 1000.0

    unloaded = clean_copy(box)
    structure_path = structure_dir / f"{box_id(strain, 'unload', mode_index, sign_label)}.extxyz"
    structure_path.parent.mkdir(parents=True, exist_ok=True)
    write(structure_path, unloaded, format="extxyz")
    record = {
        "kind": "unload",
        "strain": strain,
        "mode": MODE_NAMES[mode_index],
        "mode_index": mode_index,
        "sign": sign_label,
        "fmax_target_eV_per_A": fmax_target,
        "max_steps": max_steps,
        "steps_taken": steps,
        "converged": converged,
        "cap_hit": bool(steps >= max_steps and not converged),
        "final_fmax_eV_per_A": final_fmax,
        "potential_energy_eV": energy,
        "delta_energy_meV_per_atom": float(delta_energy),
        "abs_delta_energy_meV_per_atom": float(abs(delta_energy)),
        "max_displacement_A": float(displacement.max()),
        "rms_displacement_A": float(np.sqrt(np.mean(displacement**2))),
        "stress_voigt_GPa": stress.tolist(),
        "wall_seconds": wall_seconds,
        "structure": structure_path.relative_to(REPO_ROOT).as_posix(),
    }
    save_json(path, record)
    return record


def tensor_from_records(records: dict[tuple[int, str], dict]) -> np.ndarray:
    tensor = np.zeros((6, 6), dtype=float)
    for mode_index in range(6):
        plus = np.asarray(records[(mode_index, "plus")]["stress_voigt_GPa"], dtype=float)
        minus = np.asarray(records[(mode_index, "minus")]["stress_voigt_GPa"], dtype=float)
        strain = float(records[(mode_index, "plus")]["strain"])
        tensor[:, mode_index] = (plus - minus) / (2.0 * strain)
    return tensor


def run_strain(
    calc,
    atoms0: Atoms,
    energy0: float,
    strain: float,
    work_dir: Path,
    structure_dir: Path,
    fmax_target: float,
    max_steps: int,
) -> dict:
    fixed_records = {}
    relaxed_records = {}
    unload_records = {}
    capped = []
    for mode_index, (_, basis) in enumerate(MODES):
        for sign_label, sign in SIGNS:
            fixed = evaluate_fixed(
                calc, atoms0, basis, strain, mode_index, sign_label, sign, work_dir
            )
            relaxed, relaxed_atoms = evaluate_relaxed(
                calc,
                atoms0,
                basis,
                strain,
                mode_index,
                sign_label,
                sign,
                work_dir,
                structure_dir,
                fmax_target,
                max_steps,
            )
            unload = evaluate_unload(
                calc,
                atoms0,
                relaxed_atoms,
                strain,
                mode_index,
                sign_label,
                work_dir,
                structure_dir,
                energy0,
                fmax_target,
                max_steps,
            )
            fixed_records[(mode_index, sign_label)] = fixed
            relaxed_records[(mode_index, sign_label)] = relaxed
            unload_records[(mode_index, sign_label)] = unload
            if relaxed["cap_hit"]:
                capped.append(
                    {
                        "strain": strain,
                        "box": box_id(strain, "relaxed", mode_index, sign_label),
                        "steps": relaxed["steps_taken"],
                        "final_fmax_eV_per_A": relaxed["final_fmax_eV_per_A"],
                    }
                )
            if unload["cap_hit"]:
                capped.append(
                    {
                        "strain": strain,
                        "box": box_id(strain, "unload", mode_index, sign_label),
                        "steps": unload["steps_taken"],
                        "final_fmax_eV_per_A": unload["final_fmax_eV_per_A"],
                    }
                )
            print(
                f"eps={strain:.3f} mode={MODE_NAMES[mode_index]} {sign_label} "
                f"relaxed={relaxed['steps_taken']}st/"
                f"{relaxed['final_fmax_eV_per_A']:.5f}/"
                f"{relaxed['wall_seconds']:.1f}s "
                f"unload={unload['steps_taken']}st/"
                f"{unload['final_fmax_eV_per_A']:.5f}/"
                f"{unload['wall_seconds']:.1f}s",
                flush=True,
            )

    c_fixed = tensor_from_records(fixed_records)
    c_relaxed = tensor_from_records(relaxed_records)
    moduli_fixed = vrh_moduli(c_fixed)
    moduli_relaxed = vrh_moduli(c_relaxed)
    delta_g = (
        (moduli_relaxed["G_GPa"] - moduli_fixed["G_GPa"])
        / moduli_fixed["G_GPa"]
        * 100.0
    )
    delta_b = (
        (moduli_relaxed["B_GPa"] - moduli_fixed["B_GPa"])
        / moduli_fixed["B_GPa"]
        * 100.0
    )

    relaxed_steps = [record["steps_taken"] for record in relaxed_records.values()]
    unload_steps = [record["steps_taken"] for record in unload_records.values()]
    fixed_wall = sum(record["wall_seconds"] for record in fixed_records.values())
    relaxed_wall = sum(record["wall_seconds"] for record in relaxed_records.values())
    unload_wall = sum(record["wall_seconds"] for record in unload_records.values())

    return {
        "strain": strain,
        "C_fixed_raw_GPa": c_fixed.tolist(),
        "C_relaxed_raw_GPa": c_relaxed.tolist(),
        "fixed": moduli_fixed,
        "relaxed": moduli_relaxed,
        "delta_G_percent": float(delta_g),
        "delta_B_percent": float(delta_b),
        "max_unloading_abs_delta_energy_meV_per_atom": float(
            max(record["abs_delta_energy_meV_per_atom"] for record in unload_records.values())
        ),
        "max_unloading_displacement_A": float(
            max(record["max_displacement_A"] for record in unload_records.values())
        ),
        "max_final_fmax_relaxed_eV_per_A": float(
            max(record["final_fmax_eV_per_A"] for record in relaxed_records.values())
        ),
        "max_final_fmax_unload_eV_per_A": float(
            max(record["final_fmax_eV_per_A"] for record in unload_records.values())
        ),
        "lbfgs_steps": {
            "relaxed_mean_per_box": float(np.mean(relaxed_steps)),
            "relaxed_min": int(np.min(relaxed_steps)),
            "relaxed_max": int(np.max(relaxed_steps)),
            "unload_mean_per_box": float(np.mean(unload_steps)),
            "unload_min": int(np.min(unload_steps)),
            "unload_max": int(np.max(unload_steps)),
            "combined_mean_per_box": float(np.mean(relaxed_steps + unload_steps)),
        },
        "wall_seconds": {
            "fixed": float(fixed_wall),
            "relaxed": float(relaxed_wall),
            "unload": float(unload_wall),
            "total": float(fixed_wall + relaxed_wall + unload_wall),
        },
        "capped_boxes": capped,
        "boxes": {
            "fixed": {f"m{k}_{s}": v for (k, s), v in fixed_records.items()},
            "relaxed": {f"m{k}_{s}": v for (k, s), v in relaxed_records.items()},
            "unload": {f"m{k}_{s}": v for (k, s), v in unload_records.items()},
        },
    }


def write_report(payload: dict, report_path: Path) -> None:
    p0 = payload["tight_p0"]
    p0_final = p0["final_state"]
    results = payload["strains"]
    previous = payload["previous"]
    comparison = payload["comparison"]

    lines = []
    lines.append("# Tight-tolerance strain convergence check")
    lines.append("")
    lines.append(
        "**Scope:** follow-up on the saved seed-42 `data/structures/glass_p0.extxyz`. "
        "No new MD was run. This is a feasibility/effect-size check, not a "
        "replication of arXiv:2611.34156; no experimental comparison and no "
        "causal claim about that work."
    )
    lines.append("")
    lines.append("## Tight zero-pressure state")
    lines.append("")
    lines.append(
        f"`FrechetCellFilter` + LBFGS, `fmax <= 0.001 eV/Å`, max 400 steps: "
        f"**{p0['steps_taken']} steps**, converged = {p0['converged']}, "
        f"final fmax = {p0['final_state']['fmax_eV_per_A']:.6f} eV/Å."
    )
    lines.append("")
    lines.append(
        f"Equilibrium density **{p0_final['density_g_cm3']:.4f} g/cm³**; maximum "
        f"residual stress **{p0_final['max_abs_stress_GPa']:.4f} GPa**; "
        f"pressure {p0_final['pressure_GPa']:.4f} GPa."
    )
    lines.append("")
    lines.append("## Elastic convergence at `fmax <= 0.001 eV/Å`")
    lines.append("")
    lines.append(
        "| ε | B fixed | B relaxed | G fixed | G relaxed | ΔG (%) | max abs ΔE_return | max return disp | mean LBFGS steps (relax/unload) | wall (s) |"
    )
    lines.append(
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for strain in payload["strain_values"]:
        result = results[f"{strain:.3f}"]
        steps = result["lbfgs_steps"]
        lines.append(
            f"| {strain:.3f} | {result['fixed']['B_GPa']:.3f} | "
            f"{result['relaxed']['B_GPa']:.3f} | "
            f"{result['fixed']['G_GPa']:.3f} | "
            f"{result['relaxed']['G_GPa']:.3f} | "
            f"{result['delta_G_percent']:.2f} | "
            f"{result['max_unloading_abs_delta_energy_meV_per_atom']:.5f} | "
            f"{result['max_unloading_displacement_A']:.4f} | "
            f"{steps['relaxed_mean_per_box']:.1f} / "
            f"{steps['unload_mean_per_box']:.1f} | "
            f"{result['wall_seconds']['total']:.2f} |"
        )
    lines.append("")
    total_measured = p0["wall_seconds"] + sum(
        results[f"{strain:.3f}"]["wall_seconds"]["total"]
        for strain in payload["strain_values"]
    )
    lines.append(
        f"Total measured tight-p0 + three-amplitude wall time: "
        f"**{total_measured:.2f} s** ({total_measured / 3600.0:.3f} h)."
    )
    lines.append("")
    lines.append(
        "B and G are Voigt-Reuss-Hill values in GPa from symmetrized 6×6 "
        "tensors. ΔG is relative to the fixed-atom G at the same strain. "
        "The last column is the summed fixed + relaxed + unloading wall time."
    )
    lines.append("")
    lines.append("## Comparison with the earlier 0.005 eV/Å sweep")
    lines.append("")
    lines.append(
        "| ε | G relaxed, 0.005 tol (GPa) | G relaxed, 0.001 tol (GPa) | change (GPa) |"
    )
    lines.append("|---:|---:|---:|---:|")
    for strain in (0.002, 0.005):
        key = f"{strain:.3f}"
        lines.append(
            f"| {strain:.3f} | {previous[key]['G_relaxed_GPa']:.3f} | "
            f"{results[key]['relaxed']['G_GPa']:.3f} | "
            f"{comparison[f'change_G_{key}_GPa']:+.3f} |"
        )
    lines.append("")
    lines.append(
        f"The 0.002→0.005 relaxed-G gap is **{comparison['tight_gap_GPa']:.3f} GPa** "
        f"at tight tolerance versus **{comparison['previous_gap_GPa']:.3f} GPa** "
        f"in the earlier sweep. Tightening changes the two G values by at most "
        f"**{comparison['max_abs_change_GPa']:.3f} GPa**."
    )
    lines.append("")
    full_range = (
        results["0.001"]["relaxed"]["G_GPa"]
        - results["0.005"]["relaxed"]["G_GPa"]
    )
    full_range_percent = full_range / results["0.001"]["relaxed"]["G_GPa"] * 100.0
    lines.append(
        f"Across the full 0.001-to-0.005 range, tight-tolerance G varies by only "
        f"**{full_range:.3f} GPa** (about {full_range_percent:.1f}%)."
    )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(comparison["conclusion"])
    lines.append("")
    lines.append(
        "The relaxed-atom result is a local fixed-cell minimization, not a "
        "global search. "
        + (
            "The tight sweep shows that the earlier apparent strain dependence "
            "was dominated by the 0.005 eV/Å LBFGS stopping tolerance; the "
            "residual tight-tolerance variation is small. "
            if comparison.get("tolerance_is_main_driver")
            else "The tight tolerance establishes that the reported difference "
            "is not an artifact of the 0.005 eV/Å stopping tolerance. "
        )
        + "It does not identify a microscopic mechanism or make a causal claim "
        "about arXiv:2611.34156."
    )
    lines.append("")
    lines.append("## Box convergence")
    lines.append("")
    capped = payload["capped_boxes"]
    if capped:
        lines.append(
            f"**{len(capped)} box(es)** hit the 300-step cap; details are in "
            "`results/convergence_check.json`."
        )
        lines.append("")
        lines.append("| ε | Box | Steps | Final fmax (eV/Å) |")
        lines.append("|---:|---|---:|---:|")
        for item in capped:
            lines.append(
                f"| {item['strain']:.3f} | {item['box']} | {item['steps']} | "
                f"{item['final_fmax_eV_per_A']:.6f} |"
            )
    else:
        lines.append(
            "No box hit its 300-step LBFGS cap. All relaxed and unloaded boxes "
            "met the 0.001 eV/Å target."
        )
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append("- `data/structures/glass_p0_tight.extxyz` — tightened p0 glass.")
    lines.append("- `results/convergence_check.json` — full tensors, per-box results, runtimes.")
    lines.append("- `results/convergence_work/` — per-box checkpoints.")
    lines.append("- `data/structures/convergence/` — relaxed/unloaded box structures.")
    lines.append("")
    lines.append("**STOP.** No replica MD was run in this check.")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {report_path.relative_to(REPO_ROOT).as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "p0", "elastic"], default="all")
    parser.add_argument("--force-p0", action="store_true")
    parser.add_argument("--strains", nargs="+", type=float, default=[0.001, 0.002, 0.005])
    parser.add_argument("--fmax", type=float, default=0.001)
    parser.add_argument("--max-relax-steps", type=int, default=300)
    parser.add_argument("--output", default="results/convergence_check.json")
    parser.add_argument("--report", default="CONVERGENCE_CHECK.md")
    args = parser.parse_args()

    started = time.perf_counter()
    work_dir = REPO_ROOT / "results/convergence_work"
    structure_dir = REPO_ROOT / "data/structures/convergence"
    work_dir.mkdir(parents=True, exist_ok=True)
    structure_dir.mkdir(parents=True, exist_ok=True)

    print(f"model_label={MODEL_LABEL}")
    print(f"stage={args.stage} fmax={args.fmax} max_relax_steps={args.max_relax_steps}")
    load_start = time.perf_counter()
    from mace.calculators import mace_mp

    calc = mace_mp(model=MODEL_KEY, device="cpu", default_dtype="float64")
    model_load_seconds = time.perf_counter() - load_start

    p0_summary = tighten_p0(calc, force=args.force_p0)
    if args.stage == "p0":
        print(f"p0 stage complete; wall_seconds={time.perf_counter() - started:.3f}")
        return

    tight_path = REPO_ROOT / "data/structures/glass_p0_tight.extxyz"
    atoms0 = read(tight_path)
    atoms0.pbc = True
    if len(atoms0) != N_ATOMS:
        raise ValueError(f"expected {N_ATOMS} atoms, got {len(atoms0)}")
    calc.reset()
    atoms0.calc = calc
    energy0 = float(atoms0.get_potential_energy())

    results = {}
    capped = []
    for strain in args.strains:
        print(f"--- strain {strain:.3f} ---", flush=True)
        result = run_strain(
            calc,
            atoms0,
            energy0,
            strain,
            work_dir,
            structure_dir,
            args.fmax,
            args.max_relax_steps,
        )
        results[f"{strain:.3f}"] = result
        capped.extend(result["capped_boxes"])

    previous = {}
    previous_gap = None
    prior_path = REPO_ROOT / "results/pilot_results.json"
    if prior_path.exists():
        prior = load_json(prior_path)
        for strain in (0.002, 0.005):
            key = f"{strain:.3f}"
            if key in prior["elastic"]["results"]:
                previous[key] = {
                    "G_relaxed_GPa": float(prior["elastic"]["results"][key]["relaxed"]["G_GPa"]),
                    "B_relaxed_GPa": float(prior["elastic"]["results"][key]["relaxed"]["B_GPa"]),
                }
        if "0.002" in previous and "0.005" in previous:
            previous_gap = previous["0.002"]["G_relaxed_GPa"] - previous["0.005"]["G_relaxed_GPa"]

    comparison = {}
    if "0.002" in previous and "0.005" in previous:
        for key in ("0.002", "0.005"):
            comparison[f"change_G_{key}_GPa"] = float(
                results[key]["relaxed"]["G_GPa"] - previous[key]["G_relaxed_GPa"]
            )
        tight_gap = float(
            results["0.002"]["relaxed"]["G_GPa"] - results["0.005"]["relaxed"]["G_GPa"]
        )
        max_abs_change = max(
            abs(comparison["change_G_0.002_GPa"]),
            abs(comparison["change_G_0.005_GPa"]),
        )
        comparison["tight_gap_GPa"] = tight_gap
        comparison["previous_gap_GPa"] = float(previous_gap)
        comparison["max_abs_change_GPa"] = float(max_abs_change)
        if max_abs_change < 0.5 * abs(tight_gap):
            comparison["tolerance_is_main_driver"] = False
            comparison["conclusion"] = (
                f"Tightening the LBFGS tolerance changes G_relaxed by at most "
                f"{max_abs_change:.3f} GPa, while the 0.002-to-0.005 difference "
                f"remains {tight_gap:.3f} GPa. The difference is therefore not "
                "explained by the 0.005 eV/A stopping tolerance; it is genuine "
                "strain-dependent non-affine softening of this glass at fixed "
                "cell (a soft-spot-like response)."
            )
        else:
            comparison["tolerance_is_main_driver"] = True
            gap_percent = tight_gap / results["0.005"]["relaxed"]["G_GPa"] * 100.0
            comparison["gap_percent_of_G"] = float(gap_percent)
            comparison["conclusion"] = (
                f"Tightening the LBFGS tolerance lowers G_relaxed(0.002) by "
                f"{abs(comparison['change_G_0.002_GPa']):.3f} GPa and "
                f"G_relaxed(0.005) by {abs(comparison['change_G_0.005_GPa']):.3f} "
                f"GPa. The 0.002-to-0.005 gap collapses from "
                f"{previous_gap:.3f} GPa to {tight_gap:.3f} GPa "
                f"(about {gap_percent:.1f}% of G). The earlier apparent strain "
                "dependence was therefore dominated by the 0.005 eV/A LBFGS "
                "stopping tolerance, not by genuine soft-spot nonlinearity at "
                "these amplitudes."
            )
    else:
        comparison["conclusion"] = (
            "The earlier pilot_results.json was not available, so only the "
            "tight-tolerance values are reported."
        )

    payload = {
        "step": "convergence-check",
        "scope": "seed-42 saved glass; no new MD",
        "model": {
            "label": MODEL_LABEL,
            "checkpoint_key": MODEL_KEY,
            "device": "cpu",
            "default_dtype": "float64",
            "model_load_seconds": model_load_seconds,
        },
        "input_structure": "data/structures/glass_p0.extxyz",
        "tight_p0": p0_summary,
        "protocol": {
            "p0_fmax_eV_per_A": 0.001,
            "p0_max_steps": 400,
            "box_fmax_eV_per_A": args.fmax,
            "box_max_steps": args.max_relax_steps,
        },
        "strain_values": args.strains,
        "strains": results,
        "previous": previous,
        "comparison": comparison,
        "capped_boxes": capped,
        "wall_seconds": {
            "total": float(
                p0_summary["wall_seconds"]
                + sum(value["wall_seconds"]["total"] for value in results.values())
            ),
            "tight_p0": p0_summary["wall_seconds"],
            "strains": {key: value["wall_seconds"]["total"] for key, value in results.items()},
        },
        "artifacts": {
            "tight_p0": "data/structures/glass_p0_tight.extxyz",
            "p0_summary": "results/convergence_p0_summary.json",
            "convergence_json": args.output,
            "convergence_report": args.report,
            "work": "results/convergence_work",
            "structures": "data/structures/convergence",
        },
    }
    save_json(REPO_ROOT / args.output, payload)
    write_report(payload, REPO_ROOT / args.report)

    print("")
    print("strain  B_fixed  B_relaxed  G_fixed  G_relaxed  dG%  max|dE|  max_disp  steps(relax/unload)  wall_s")
    for strain in args.strains:
        result = results[f"{strain:.3f}"]
        steps = result["lbfgs_steps"]
        print(
            f"{strain:.3f}  {result['fixed']['B_GPa']:.3f}  "
            f"{result['relaxed']['B_GPa']:.3f}  "
            f"{result['fixed']['G_GPa']:.3f}  "
            f"{result['relaxed']['G_GPa']:.3f}  "
            f"{result['delta_G_percent']:.2f}  "
            f"{result['max_unloading_abs_delta_energy_meV_per_atom']:.5f}  "
            f"{result['max_unloading_displacement_A']:.4f}  "
            f"{steps['relaxed_mean_per_box']:.1f}/{steps['unload_mean_per_box']:.1f}  "
            f"{result['wall_seconds']['total']:.2f}"
        )
    print("")
    print(f"comparison: {comparison.get('conclusion', 'not available')}")
    print(f"total_wall_seconds={payload['wall_seconds']['total']:.2f}")


if __name__ == "__main__":
    main()
