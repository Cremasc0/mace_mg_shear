"""Prepared (not yet run) resumable four-replica pipeline for seeds 43-46.

Each replica:
  * builds a fresh 108-atom Cu46.3Zr46.3Al7.4 cell from its own seed
    (7.0 g/cm3 target, soft-sphere push-off to >= 2.2 A)
  * runs exactly the same 2,500-step quench schedule as seed 42:
      750 steps at 2000 K
      1250 steps linear 2000 K -> 300 K
      500 steps at 300 K
    with Langevin NVT, dt = 2 fs, friction 0.01 fs^-1
  * relaxes the quenched glass to p0 with FrechetCellFilter + LBFGS
    (`fmax <= 0.001 eV/A`, default max 1000 steps; seed 43 needed 627 steps,
    so a 400-step cap is not sufficient for every replica)
  * computes fixed-atom and relaxed-atom elastic tensors at
    strain = 0.001, 0.002, 0.005 with LBFGS fmax <= 0.001 eV/A
  * performs the unloading/return check for every relaxed strained box.

Checkpoint behavior:
  * results/seed_<S>_elastic.json is the completion marker for a seed.
    If it exists, that entire seed is skipped.
  * quench and p0 checkpoints are reused if their structures and summaries
    exist, so an interruption after either stage does not repeat it.
  * every strained/unloaded box has its own JSON (and, where needed, extxyz)
    checkpoint under results/replica_work/seed_<S>/, so an interrupted
    elastic stage resumes box by box.

Do not execute this script until the human approves the four replicas.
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
from ase import units
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from step2_benchmark import build_initial_cell
from convergence_check import (
    MODEL_KEY,
    MODEL_LABEL,
    N_ATOMS,
    density_g_cm3,
    run_strain,
)
from step4_elastic import clean_copy, fmax_from_forces, load_json, save_json, stress_gpa

torch.set_num_threads(6)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = [43, 44, 45, 46]
DEFAULT_STRAINS = [0.001, 0.002, 0.005]
MELT_STEPS = 750
QUENCH_STEPS = 1250
EQUIL_STEPS = 500
TIMESTEP_FS = 2.0
MELT_TEMPERATURE = 2000.0
FINAL_TEMPERATURE = 300.0
FRICTION_PER_FS = 0.01


def quench_paths(seed: int) -> tuple[Path, Path, Path]:
    structure = REPO_ROOT / f"data/structures/seed_{seed}_quenched.extxyz"
    summary = REPO_ROOT / f"results/seed_{seed}_quench_summary.json"
    log = REPO_ROOT / f"results/seed_{seed}_quench_log.csv"
    return structure, summary, log


def p0_paths(seed: int) -> tuple[Path, Path]:
    structure = REPO_ROOT / f"data/structures/seed_{seed}_p0.extxyz"
    summary = REPO_ROOT / f"results/seed_{seed}_p0_summary.json"
    return structure, summary


def elastic_paths(seed: int) -> tuple[Path, Path, Path]:
    result = REPO_ROOT / f"results/seed_{seed}_elastic.json"
    work = REPO_ROOT / f"results/replica_work/seed_{seed}"
    structures = REPO_ROOT / f"data/structures/replicas/seed_{seed}"
    return result, work, structures


def existing_quench_summary(seed: int, calc) -> dict:
    structure_path, summary_path, _ = quench_paths(seed)
    atoms = read(structure_path)
    atoms.pbc = True
    calc.reset()
    atoms.calc = calc
    density = density_g_cm3(atoms)
    energy = float(atoms.get_potential_energy())
    fmax = fmax_from_forces(atoms.get_forces())
    summary = {
        "seed": seed,
        "resumed_without_summary": True,
        "output_structure": structure_path.relative_to(REPO_ROOT).as_posix(),
        "protocol": {
            "melt_steps": MELT_STEPS,
            "quench_steps": QUENCH_STEPS,
            "equil_steps": EQUIL_STEPS,
            "timestep_fs": TIMESTEP_FS,
            "total_simulated_ps": (MELT_STEPS + QUENCH_STEPS + EQUIL_STEPS) * TIMESTEP_FS / 1000.0,
            "quench_rate_K_per_s": (MELT_TEMPERATURE - FINAL_TEMPERATURE)
            / (QUENCH_STEPS * TIMESTEP_FS * 1.0e-15),
        },
        "final_state": {
            "density_g_cm3": density,
            "potential_energy_eV": energy,
            "fmax_eV_per_A": fmax,
            "temperature_K": None,
        },
        "wall_seconds": 0.0,
    }
    save_json(summary_path, summary)
    print(f"seed {seed}: reused quench structure without summary", flush=True)
    return summary


def run_quench(seed: int, calc) -> dict:
    structure_path, summary_path, log_path = quench_paths(seed)
    if structure_path.exists() and summary_path.exists():
        print(f"seed {seed}: quench checkpoint exists", flush=True)
        return load_json(summary_path)
    if structure_path.exists() and not summary_path.exists():
        return existing_quench_summary(seed, calc)

    structure_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    atoms, cell_details = build_initial_cell(seed=seed, sigma=2.70)
    if len(atoms) != N_ATOMS:
        raise ValueError(f"expected {N_ATOMS} atoms, got {len(atoms)}")
    atoms.pbc = True
    calc.reset()
    atoms.calc = calc
    initial_energy = float(atoms.get_potential_energy())
    initial_fmax = fmax_from_forces(atoms.get_forces())

    MaxwellBoltzmannDistribution(
        atoms,
        temperature_K=MELT_TEMPERATURE,
        rng=np.random.default_rng(seed + 100),
        force_temp=True,
    )
    Stationary(atoms)
    dyn = Langevin(
        atoms,
        timestep=TIMESTEP_FS * units.fs,
        temperature_K=MELT_TEMPERATURE,
        friction=FRICTION_PER_FS / units.fs,
        fixcm=True,
        rng=np.random.default_rng(seed + 200),
    )

    log_handle = log_path.open("w", encoding="utf-8")
    log_handle.write("step,phase,target_temperature_K,temperature_K,potential_energy_eV,step_seconds\n")
    log_handle.flush()
    phase_temperatures = {"melt": [], "quench": [], "equil": []}
    phase_seconds = {"melt": 0.0, "quench": 0.0, "equil": 0.0}
    step_counter = 0

    def run_phase(count: int, phase: str, temperature_fn) -> None:
        nonlocal step_counter
        for index in range(count):
            target = temperature_fn(index)
            dyn.set_temperature(temperature_K=target)
            start = time.perf_counter()
            dyn.run(1)
            elapsed = time.perf_counter() - start
            temperature = float(atoms.get_temperature())
            energy = float(atoms.get_potential_energy())
            step_counter += 1
            log_handle.write(
                f"{step_counter},{phase},{target:.6f},{temperature:.6f},"
                f"{energy:.9f},{elapsed:.9f}\n"
            )
            if (index + 1) % 25 == 0:
                log_handle.flush()
            phase_temperatures[phase].append(temperature)
            phase_seconds[phase] += elapsed
            if (index + 1) % 100 == 0 or index == 0:
                print(
                    f"seed {seed} {phase} {index + 1}/{count} "
                    f"T_target={target:.1f} K T={temperature:.1f} K E={energy:.6f} eV",
                    flush=True,
                )

    start_all = time.perf_counter()
    run_phase(MELT_STEPS, "melt", lambda _: MELT_TEMPERATURE)
    run_phase(
        QUENCH_STEPS,
        "quench",
        lambda index: MELT_TEMPERATURE
        + (FINAL_TEMPERATURE - MELT_TEMPERATURE) * index / QUENCH_STEPS,
    )
    run_phase(EQUIL_STEPS, "equil", lambda _: FINAL_TEMPERATURE)
    log_handle.close()

    final_energy = float(atoms.get_potential_energy())
    final_temperature = float(atoms.get_temperature())
    final_fmax = fmax_from_forces(atoms.get_forces())
    final_density = density_g_cm3(atoms)

    glass = clean_copy(atoms)
    glass.info["seed"] = seed
    glass.info["composition"] = "Cu46.3Zr46.3Al7.4"
    glass.info["total_steps"] = MELT_STEPS + QUENCH_STEPS + EQUIL_STEPS
    glass.info["timestep_fs"] = TIMESTEP_FS
    glass.info["quench_rate_K_per_s"] = (MELT_TEMPERATURE - FINAL_TEMPERATURE) / (
        QUENCH_STEPS * TIMESTEP_FS * 1.0e-15
    )
    write(structure_path, glass, format="extxyz")

    phases = {}
    for phase in ("melt", "quench", "equil"):
        temperatures = np.asarray(phase_temperatures[phase], dtype=float)
        phases[phase] = {
            "steps": len(temperatures),
            "seconds": float(phase_seconds[phase]),
            "simulated_ps": len(temperatures) * TIMESTEP_FS / 1000.0,
            "mean_temperature_K": float(temperatures.mean()),
            "min_temperature_K": float(temperatures.min()),
            "max_temperature_K": float(temperatures.max()),
        }

    summary = {
        "seed": seed,
        "composition": "Cu46.3Zr46.3Al7.4",
        "n_atoms": len(atoms),
        "cell": cell_details,
        "protocol": {
            "ensemble": "Langevin NVT",
            "timestep_fs": TIMESTEP_FS,
            "friction_per_fs": FRICTION_PER_FS,
            "melt_temperature_K": MELT_TEMPERATURE,
            "melt_steps": MELT_STEPS,
            "quench_steps": QUENCH_STEPS,
            "quench_start_temperature_K": MELT_TEMPERATURE,
            "quench_end_temperature_K": FINAL_TEMPERATURE,
            "equil_steps": EQUIL_STEPS,
            "total_steps": MELT_STEPS + QUENCH_STEPS + EQUIL_STEPS,
            "total_simulated_ps": (MELT_STEPS + QUENCH_STEPS + EQUIL_STEPS) * TIMESTEP_FS / 1000.0,
            "quench_rate_K_per_s": (MELT_TEMPERATURE - FINAL_TEMPERATURE)
            / (QUENCH_STEPS * TIMESTEP_FS * 1.0e-15),
            "velocity_seed": seed + 100,
            "md_seed": seed + 200,
        },
        "initial_state": {
            "potential_energy_eV": initial_energy,
            "fmax_eV_per_A": initial_fmax,
        },
        "final_state": {
            "potential_energy_eV": final_energy,
            "temperature_K": final_temperature,
            "fmax_eV_per_A": final_fmax,
            "density_g_cm3": final_density,
            "volume_A3": float(atoms.get_volume()),
        },
        "phases": phases,
        "output_structure": structure_path.relative_to(REPO_ROOT).as_posix(),
        "log": log_path.relative_to(REPO_ROOT).as_posix(),
        "wall_seconds": time.perf_counter() - start_all,
    }
    save_json(summary_path, summary)
    print(
        f"seed {seed}: quench done T={final_temperature:.1f} K "
        f"density={final_density:.6f} g/cm3 wall={summary['wall_seconds']:.1f} s",
        flush=True,
    )
    return summary


def existing_p0_summary(seed: int, calc) -> dict:
    structure_path, summary_path = p0_paths(seed)
    atoms = read(structure_path)
    atoms.pbc = True
    calc.reset()
    atoms.calc = calc
    stress = stress_gpa(atoms)
    max_stress = float(np.max(np.abs(stress)))
    pressure = float(-np.trace(
        np.array(
            [
                [stress[0], stress[5], stress[4]],
                [stress[5], stress[1], stress[3]],
                [stress[4], stress[3], stress[2]],
            ]
        )
    ) / 3.0)
    summary = {
        "seed": seed,
        "resumed_without_summary": True,
        "output_structure": structure_path.relative_to(REPO_ROOT).as_posix(),
        "steps_taken": None,
        "converged": None,
        "cap_hit": None,
        "wall_seconds": 0.0,
        "final_state": {
            "density_g_cm3": density_g_cm3(atoms),
            "potential_energy_eV": float(atoms.get_potential_energy()),
            "fmax_eV_per_A": fmax_from_forces(atoms.get_forces()),
            "max_abs_stress_GPa": max_stress,
            "pressure_GPa": pressure,
            "stress_voigt_GPa": stress.tolist(),
        },
    }
    save_json(summary_path, summary)
    print(f"seed {seed}: reused p0 structure without summary", flush=True)
    return summary


def run_p0(seed: int, calc, fmax_target: float, max_steps: int) -> dict:
    structure_path, summary_path = p0_paths(seed)
    if structure_path.exists() and summary_path.exists():
        print(f"seed {seed}: p0 checkpoint exists", flush=True)
        return load_json(summary_path)
    if structure_path.exists() and not summary_path.exists():
        return existing_p0_summary(seed, calc)

    quench_structure, quench_summary_path, _ = quench_paths(seed)
    if not quench_structure.exists():
        raise FileNotFoundError(quench_structure.relative_to(REPO_ROOT).as_posix())
    atoms = read(quench_structure)
    atoms.pbc = True
    calc.reset()
    atoms.calc = calc

    from ase.filters import FrechetCellFilter
    from ase.optimize import LBFGS

    optimizer = LBFGS(FrechetCellFilter(atoms), logfile=None, maxstep=0.2)
    start = time.perf_counter()
    converged = bool(optimizer.run(fmax=fmax_target, steps=max_steps))
    wall_seconds = time.perf_counter() - start
    steps = int(optimizer.get_number_of_steps())
    stress = stress_gpa(atoms)
    max_stress = float(np.max(np.abs(stress)))
    pressure = float(-np.trace(
        np.array(
            [
                [stress[0], stress[5], stress[4]],
                [stress[5], stress[1], stress[3]],
                [stress[4], stress[3], stress[2]],
            ]
        )
    ) / 3.0)

    p0 = clean_copy(atoms)
    p0.info["seed"] = seed
    p0.info["density_g_cm3"] = density_g_cm3(atoms)
    p0.info["max_abs_stress_GPa"] = max_stress
    write(structure_path, p0, format="extxyz")

    summary = {
        "seed": seed,
        "input_structure": quench_structure.relative_to(REPO_ROOT).as_posix(),
        "output_structure": structure_path.relative_to(REPO_ROOT).as_posix(),
        "method": "FrechetCellFilter + LBFGS",
        "fmax_target_eV_per_A": fmax_target,
        "max_steps": max_steps,
        "steps_taken": steps,
        "converged": converged,
        "cap_hit": bool(steps >= max_steps and not converged),
        "wall_seconds": wall_seconds,
        "final_state": {
            "density_g_cm3": density_g_cm3(atoms),
            "potential_energy_eV": float(atoms.get_potential_energy()),
            "fmax_eV_per_A": fmax_from_forces(atoms.get_forces()),
            "max_abs_stress_GPa": max_stress,
            "pressure_GPa": pressure,
            "stress_voigt_GPa": stress.tolist(),
            "volume_A3": float(atoms.get_volume()),
            "lattice_A": atoms.cell.array.tolist(),
        },
    }
    save_json(summary_path, summary)
    print(
        f"seed {seed}: p0 done steps={steps} converged={converged} "
        f"max|stress|={max_stress:.5f} GPa wall={wall_seconds:.1f} s",
        flush=True,
    )
    return summary


def run_elastic(
    seed: int,
    calc,
    strains: list[float],
    fmax_target: float,
    max_steps: int,
    quench_summary: dict,
    p0_summary: dict,
) -> dict:
    result_path, work_dir, structure_dir = elastic_paths(seed)
    if result_path.exists():
        print(f"seed {seed}: elastic result exists", flush=True)
        return load_json(result_path)

    p0_structure, _ = p0_paths(seed)
    atoms0 = read(p0_structure)
    atoms0.pbc = True
    calc.reset()
    atoms0.calc = calc
    energy0 = float(atoms0.get_potential_energy())

    work_dir.mkdir(parents=True, exist_ok=True)
    structure_dir.mkdir(parents=True, exist_ok=True)

    strain_results = {}
    capped = []
    start = time.perf_counter()
    for strain in strains:
        print(f"seed {seed}: --- strain {strain:.3f} ---", flush=True)
        result = run_strain(
            calc,
            atoms0,
            energy0,
            strain,
            work_dir,
            structure_dir,
            fmax_target,
            max_steps,
        )
        strain_results[f"{strain:.3f}"] = result
        capped.extend(result["capped_boxes"])

    payload = {
        "seed": seed,
        "status": "complete",
        "model": {
            "label": MODEL_LABEL,
            "checkpoint_key": MODEL_KEY,
            "device": "cpu",
            "default_dtype": "float64",
        },
        "protocol": {
            "quench": "750 steps 2000 K; 1250 steps linear 2000->300 K; 500 steps 300 K",
            "timestep_fs": TIMESTEP_FS,
            "quench_rate_K_per_s": (MELT_TEMPERATURE - FINAL_TEMPERATURE)
            / (QUENCH_STEPS * TIMESTEP_FS * 1.0e-15),
            "p0_fmax_target_eV_per_A": p0_summary.get("fmax_target_eV_per_A"),
            "box_fmax_target_eV_per_A": fmax_target,
            "box_max_steps": max_steps,
        },
        "cell": quench_summary.get("cell"),
        "quench": quench_summary,
        "p0": p0_summary,
        "strain_values": strains,
        "strains": strain_results,
        "capped_boxes": capped,
        "wall_seconds": {
            "elastic": time.perf_counter() - start,
            "quench": quench_summary.get("wall_seconds"),
            "p0": p0_summary.get("wall_seconds"),
            "total": (
                (quench_summary.get("wall_seconds") or 0.0)
                + (p0_summary.get("wall_seconds") or 0.0)
                + (time.perf_counter() - start)
            ),
        },
        "artifacts": {
            "quenched": f"data/structures/seed_{seed}_quenched.extxyz",
            "p0": f"data/structures/seed_{seed}_p0.extxyz",
            "elastic": f"results/seed_{seed}_elastic.json",
            "work": f"results/replica_work/seed_{seed}",
            "box_structures": f"data/structures/replicas/seed_{seed}",
        },
    }
    save_json(result_path, payload)
    print(
        f"seed {seed}: elastic complete walls={payload['wall_seconds']}",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--strains", nargs="+", type=float, default=DEFAULT_STRAINS)
    parser.add_argument("--fmax", type=float, default=0.001)
    parser.add_argument("--max-relax-steps", type=int, default=300)
    parser.add_argument("--p0-fmax", type=float, default=0.001)
    parser.add_argument("--p0-max-steps", type=int, default=1000)
    parser.add_argument(
        "--plan",
        action="store_true",
        help="print the planned seed/stage actions and exit without loading a model",
    )
    args = parser.parse_args()

    seeds = list(dict.fromkeys(args.seeds))
    for seed in seeds:
        result_path, _, _ = elastic_paths(seed)
        print(
            f"seed {seed}: {'SKIP (elastic complete)' if result_path.exists() else 'PENDING'}"
        )
        if not result_path.exists():
            quench_structure, quench_summary, _ = quench_paths(seed)
            p0_structure, p0_summary = p0_paths(seed)
            print(
                f"  quench={'reuse' if quench_structure.exists() and quench_summary.exists() else 'run'}"
                f"  p0={'reuse' if p0_structure.exists() and p0_summary.exists() else 'run'}"
                f"  elastic=run"
            )
    if args.plan:
        print("plan only: no model loaded, no MD run")
        return

    pending = [seed for seed in seeds if not elastic_paths(seed)[0].exists()]
    if not pending:
        print("all requested seeds already complete")
        return

    load_start = time.perf_counter()
    from mace.calculators import mace_mp

    calc = mace_mp(model=MODEL_KEY, device="cpu", default_dtype="float64")
    print(f"model load wall={time.perf_counter() - load_start:.2f} s", flush=True)

    for seed in pending:
        print(f"===== seed {seed} =====", flush=True)
        quench_summary = run_quench(seed, calc)
        p0_summary = run_p0(seed, calc, args.p0_fmax, args.p0_max_steps)
        run_elastic(
            seed,
            calc,
            args.strains,
            args.fmax,
            args.max_relax_steps,
            quench_summary,
            p0_summary,
        )
        print(f"seed {seed}: COMPLETE", flush=True)


if __name__ == "__main__":
    main()
