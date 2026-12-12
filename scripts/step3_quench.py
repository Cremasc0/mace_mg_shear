"""Step 3: one 108-atom Cu-Zr-Al melt-quench glass.

Approved schedule (2,500 Langevin NVT steps, dt = 2 fs, total 5.0 ps):
  750 steps at 2000 K
  1250 steps linear 2000 K -> 300 K
  500 steps at 300 K

The quench rate is 1700 K / 2.5 ps = 6.8e14 K/s.  This is a fast pilot
quench, not a replication of arXiv:2611.34156.

The final structure is checkpointed to
``data/structures/glass_quenched.extxyz`` so the quench never has to be
repeated for the zero-pressure and elastic stages.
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
from ase import Atoms, units
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

torch.set_num_threads(6)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_LABEL = "mace-omat-0-medium"
MODEL_KEY = "medium-omat-0"
AMU_G = 1.66053906660e-24
N_ATOMS = 108


def clean_copy(atoms: Atoms) -> Atoms:
    return Atoms(
        symbols=atoms.get_chemical_symbols(),
        positions=atoms.positions.copy(),
        cell=atoms.cell.array.copy(),
        pbc=True,
    )


def density_g_cm3(atoms: Atoms) -> float:
    return float(np.sum(atoms.get_masses()) * AMU_G * 1.0e24 / atoms.get_volume())


def fmax_from_forces(forces: np.ndarray) -> float:
    return float(np.sqrt(np.sum(forces**2, axis=1)).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--melt-steps", type=int, default=750)
    parser.add_argument("--quench-steps", type=int, default=1250)
    parser.add_argument("--equil-steps", type=int, default=500)
    parser.add_argument(
        "--starting-structure", default="data/step2_after_md.extxyz"
    )
    parser.add_argument(
        "--output", default="data/structures/glass_quenched.extxyz"
    )
    parser.add_argument(
        "--summary", default="results/step3_quench_summary.json"
    )
    parser.add_argument(
        "--log", default="results/step3_quench_log.csv"
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    output_path = REPO_ROOT / args.output
    summary_path = REPO_ROOT / args.summary
    log_path = REPO_ROOT / args.log
    for path in (output_path, summary_path, log_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not args.force:
        print(f"checkpoint already exists: {output_path.relative_to(REPO_ROOT).as_posix()}")
        print("use --force to overwrite")
        return

    if args.melt_steps <= 0 or args.quench_steps <= 0 or args.equil_steps <= 0:
        raise ValueError("all phase step counts must be positive")

    melt_steps = args.melt_steps
    quench_steps = args.quench_steps
    equil_steps = args.equil_steps
    total_steps = melt_steps + quench_steps + equil_steps
    dt_fs = 2.0
    dt = dt_fs * units.fs
    melt_temperature = 2000.0
    final_temperature = 300.0
    friction = 0.01 / units.fs

    starting_path = REPO_ROOT / args.starting_structure
    if not starting_path.exists():
        raise FileNotFoundError(starting_path.relative_to(REPO_ROOT).as_posix())
    atoms = read(starting_path)
    atoms.pbc = True
    if len(atoms) != N_ATOMS:
        raise ValueError(f"expected {N_ATOMS} atoms, got {len(atoms)}")
    if atoms.get_chemical_formula() != "Al8Cu50Zr50":
        raise ValueError(f"unexpected composition {atoms.get_chemical_formula()}")

    print(f"model_label={MODEL_LABEL}")
    print(f"starting_structure={starting_path.relative_to(REPO_ROOT).as_posix()}")
    print(
        f"start: density={density_g_cm3(atoms):.6f} g/cm3 "
        f"V={atoms.get_volume():.4f} A3"
    )

    load_start = time.perf_counter()
    from mace.calculators import mace_mp

    calc = mace_mp(model=MODEL_KEY, device="cpu", default_dtype="float64")
    model_load_seconds = time.perf_counter() - load_start
    atoms.calc = calc

    initial_energy = float(atoms.get_potential_energy())
    initial_temperature = float(atoms.get_temperature())
    initial_fmax = fmax_from_forces(atoms.get_forces())
    initial_density = density_g_cm3(atoms)
    initial_volume = float(atoms.get_volume())

    rng_vel = np.random.default_rng(45)
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=melt_temperature, rng=rng_vel, force_temp=True
    )
    Stationary(atoms)

    rng_md = np.random.default_rng(46)
    dyn = Langevin(
        atoms,
        timestep=dt,
        temperature_K=melt_temperature,
        friction=friction,
        fixcm=True,
        rng=rng_md,
    )

    log_handle = log_path.open("w", encoding="utf-8")
    log_handle.write("step,phase,target_temperature_K,temperature_K,potential_energy_eV,step_seconds\n")
    log_handle.flush()

    phase_records = {
        "melt": {"steps": melt_steps, "temperatures": [], "seconds": 0.0},
        "quench": {"steps": quench_steps, "temperatures": [], "seconds": 0.0},
        "equil": {"steps": equil_steps, "temperatures": [], "seconds": 0.0},
    }

    def run_steps(count: int, phase: str, temperature_fn) -> None:
        for local_index in range(count):
            target_temperature = temperature_fn(local_index)
            dyn.set_temperature(temperature_K=target_temperature)
            step_start = time.perf_counter()
            dyn.run(1)
            elapsed = time.perf_counter() - step_start
            temperature = float(atoms.get_temperature())
            energy = float(atoms.get_potential_energy())
            global_step = sum(
                phase_records[name]["steps"] for name in ("melt", "quench", "equil")
                if name in phase_records and _phase_order.index(name) < _phase_order.index(phase)
            ) + local_index + 1
            log_handle.write(
                f"{global_step},{phase},{target_temperature:.6f},"
                f"{temperature:.6f},{energy:.9f},{elapsed:.9f}\n"
            )
            if (local_index + 1) % 25 == 0:
                log_handle.flush()
            phase_records[phase]["temperatures"].append(temperature)
            phase_records[phase]["seconds"] += elapsed
            if (local_index + 1) % 100 == 0 or local_index == 0:
                print(
                    f"{phase} {local_index + 1}/{count} "
                    f"T_target={target_temperature:.1f} K T={temperature:.1f} K "
                    f"E={energy:.6f} eV"
                )

    _phase_order = ["melt", "quench", "equil"]

    run_steps(melt_steps, "melt", lambda _: melt_temperature)
    run_steps(
        quench_steps,
        "quench",
        lambda index: melt_temperature
        + (final_temperature - melt_temperature) * index / quench_steps,
    )
    run_steps(equil_steps, "equil", lambda _: final_temperature)
    log_handle.close()

    final_energy = float(atoms.get_potential_energy())
    final_temperature_value = float(atoms.get_temperature())
    final_fmax = fmax_from_forces(atoms.get_forces())
    final_density = density_g_cm3(atoms)
    final_volume = float(atoms.get_volume())

    glass = clean_copy(atoms)
    glass.info["composition"] = "Cu46.3Zr46.3Al7.4"
    glass.info["total_steps"] = total_steps
    glass.info["timestep_fs"] = dt_fs
    glass.info["quench_rate_K_per_s"] = (melt_temperature - final_temperature) / (
        quench_steps * dt_fs * 1.0e-15
    )
    glass.info["protocol"] = "750_melt_1250_quench_500_equil"
    write(output_path, glass, format="extxyz")

    for phase, record in phase_records.items():
        temps = np.asarray(record["temperatures"], dtype=float)
        record["mean_temperature_K"] = float(temps.mean())
        record["min_temperature_K"] = float(temps.min())
        record["max_temperature_K"] = float(temps.max())
        record["simulated_ps"] = record["steps"] * dt_fs / 1000.0
        del record["temperatures"]

    quench_rate = (melt_temperature - final_temperature) / (
        quench_steps * dt_fs * 1.0e-15
    )
    wall_seconds = time.perf_counter() - started

    summary = {
        "step": 3,
        "model": {
            "label": MODEL_LABEL,
            "checkpoint_key": MODEL_KEY,
            "device": "cpu",
            "default_dtype": "float64",
            "model_load_seconds": model_load_seconds,
        },
        "composition": "Cu46.3Zr46.3Al7.4",
        "n_atoms": len(atoms),
        "starting_structure": args.starting_structure,
        "output_structure": args.output,
        "protocol": {
            "ensemble": "Langevin NVT",
            "timestep_fs": dt_fs,
            "friction_per_fs": 0.01,
            "melt_temperature_K": melt_temperature,
            "quench_start_temperature_K": melt_temperature,
            "quench_end_temperature_K": final_temperature,
            "melt_steps": melt_steps,
            "quench_steps": quench_steps,
            "equil_steps": equil_steps,
            "total_steps": total_steps,
            "total_simulated_ps": total_steps * dt_fs / 1000.0,
            "quench_rate_K_per_s": quench_rate,
            "quench_rate_note": "fast pilot quench; not a replication of arXiv:2611.34156",
        },
        "phases": phase_records,
        "initial_state": {
            "potential_energy_eV": initial_energy,
            "temperature_K": initial_temperature,
            "fmax_eV_per_A": initial_fmax,
            "density_g_cm3": initial_density,
            "volume_A3": initial_volume,
        },
        "final_state": {
            "potential_energy_eV": final_energy,
            "temperature_K": final_temperature_value,
            "fmax_eV_per_A": final_fmax,
            "density_g_cm3": final_density,
            "volume_A3": final_volume,
        },
        "wall_seconds": wall_seconds,
        "log": args.log,
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")

    print(
        f"final: T={final_temperature_value:.1f} K E={final_energy:.6f} eV "
        f"fmax={final_fmax:.4f} eV/A density={final_density:.6f} g/cm3"
    )
    print(f"quench_rate={quench_rate:.3e} K/s")
    print(f"wrote {output_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"wrote {summary_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"wall_seconds={wall_seconds:.3f}")


if __name__ == "__main__":
    main()
