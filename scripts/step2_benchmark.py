"""Step 2 CPU timing and memory benchmark for mace-omat-0-medium.

This script is deliberately limited to the feasibility pilot's Step 2:
build one 108-atom Cu-Zr-Al cell, run 5 warm-up + 100 Langevin NVT steps,
then one short LBFGS relaxation.  It does not quench a glass, compute an
elastic tensor, or write the pilot report.

Run from the repo root with the isolated interpreter:
    .venv_mace/Scripts/python.exe scripts/step2_benchmark.py
"""

from __future__ import annotations

import os

# Thread pinning must happen before torch / numpy / ase / mace are imported.
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_var] = "6"
# The bundled MACE checkpoint is not a weights-only state dict.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import argparse
import ctypes
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from ase import Atoms, units
from ase.io import write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.optimize import LBFGS
from scipy.optimize import minimize

torch.set_num_threads(6)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_LABEL = "mace-omat-0-medium"
MODEL_KEY = "medium-omat-0"
AMU_G = 1.66053906660e-24
SYMBOLS = ["Cu"] * 50 + ["Zr"] * 50 + ["Al"] * 8
COMPOSITION = {"Cu": 50, "Zr": 50, "Al": 8}
TARGET_DENSITY = 7.0  # g/cm^3


def peak_rss_gb() -> float:
    """Return the process peak working set in GiB."""
    if os.name != "nt":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0**2)

    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    ok = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.PeakWorkingSetSize / (1024.0**3)


def minimum_pair_distance(positions: np.ndarray, cell_length: float) -> float:
    """Minimum pair distance under the cubic minimum-image convention."""
    delta = positions[:, None, :] - positions[None, :, :]
    delta -= cell_length * np.round(delta / cell_length)
    distances = np.linalg.norm(delta, axis=2)
    np.fill_diagonal(distances, np.inf)
    return float(distances.min())


def soft_sphere_energy_grad(
    flat_positions: np.ndarray,
    cell_length: float,
    sigma: float,
    spring: float,
) -> tuple[float, np.ndarray]:
    """Harmonic soft-sphere pair potential, zero at r >= sigma."""
    positions = flat_positions.reshape(-1, 3)
    gradient = np.zeros_like(positions)
    energy = 0.0
    for i in range(len(positions) - 1):
        delta = positions[i + 1 :] - positions[i]
        delta -= cell_length * np.round(delta / cell_length)
        distances = np.linalg.norm(delta, axis=1)
        close = distances < sigma
        if not np.any(close):
            continue
        overlap = sigma - distances[close]
        energy += 0.5 * spring * float(np.sum(overlap**2))
        coefficient = (spring * overlap / distances[close])[:, None]
        gradient[i] += np.sum(coefficient * delta[close], axis=0)
        close_indices = np.nonzero(close)[0] + i + 1
        gradient[close_indices] -= coefficient * delta[close]
    return energy, gradient.ravel()


def build_initial_cell(seed: int = 42, sigma: float = 2.50) -> tuple[Atoms, dict]:
    """Random 108-atom cubic cell pushed off with a soft-sphere potential."""
    masses = Atoms(SYMBOLS).get_masses()
    total_mass = float(np.sum(masses))
    volume = total_mass * AMU_G * 1.0e24 / TARGET_DENSITY
    cell_length = float(volume ** (1.0 / 3.0))

    rng = np.random.default_rng(seed)
    initial = rng.uniform(0.0, cell_length, size=(len(SYMBOLS), 3))

    spring = 5.0
    result = minimize(
        soft_sphere_energy_grad,
        initial.ravel(),
        args=(cell_length, sigma, spring),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 2000, "maxls": 50, "ftol": 1e-12, "gtol": 1e-8},
    )
    positions = np.mod(result.x.reshape(-1, 3), cell_length)
    min_distance = minimum_pair_distance(positions, cell_length)

    atoms = Atoms(
        symbols=SYMBOLS,
        positions=positions,
        cell=np.eye(3) * cell_length,
        pbc=True,
    )
    density = float(np.sum(atoms.get_masses()) * AMU_G * 1.0e24 / atoms.get_volume())
    details = {
        "seed": seed,
        "target_density_g_cm3": TARGET_DENSITY,
        "density_g_cm3": density,
        "cell_length_A": cell_length,
        "volume_A3": float(atoms.get_volume()),
        "min_pair_distance_A": min_distance,
        "soft_sphere_sigma_A": sigma,
        "soft_sphere_spring_eV_A2": spring,
        "pushoff_nit": int(result.nit),
        "pushoff_success": bool(result.success),
        "pushoff_message": str(result.message),
        "pushoff_energy_eV": float(result.fun),
    }
    if min_distance < 2.2:
        raise RuntimeError(
            f"soft-sphere push-off left a pair at {min_distance:.4f} A "
            "(required >= 2.2 A)"
        )
    return atoms, details


def fmax_from_forces(forces: np.ndarray) -> float:
    return float(np.sqrt(np.sum(forces**2, axis=1)).max())


def project_seconds(ms_per_step: float, steps: int) -> float:
    return ms_per_step * steps / 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--md-steps", type=int, default=100)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--relax-steps", type=int, default=50)
    parser.add_argument("--soft-sphere-sigma", type=float, default=2.50)
    parser.add_argument("--output", default="results/step2_benchmark.json")
    parser.add_argument("--tag", default="production")
    args = parser.parse_args()

    started = time.perf_counter()
    out_path = REPO_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data_dir = REPO_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"model_label={MODEL_LABEL}")
    print(f"model_key={MODEL_KEY}")
    print(f"torch={torch.__version__} threads={torch.get_num_threads()}")

    load_start = time.perf_counter()
    from mace.calculators import mace_mp

    calc = mace_mp(
        model=MODEL_KEY,
        device="cpu",
        default_dtype="float64",
    )
    model_load_seconds = time.perf_counter() - load_start

    atoms, cell_details = build_initial_cell(
        seed=42, sigma=args.soft_sphere_sigma
    )
    atoms.calc = calc

    initial_energy = float(atoms.get_potential_energy())
    initial_forces = atoms.get_forces()
    initial_fmax = fmax_from_forces(initial_forces)
    print(
        f"initial: density={cell_details['density_g_cm3']:.4f} g/cm3 "
        f"min_r={cell_details['min_pair_distance_A']:.4f} A "
        f"E={initial_energy:.6f} eV fmax={initial_fmax:.4f} eV/A"
    )

    write(
        data_dir / "step2_initial_cell.extxyz",
        Atoms(
            symbols=atoms.get_chemical_symbols(),
            positions=atoms.positions.copy(),
            cell=atoms.cell.array.copy(),
            pbc=True,
        ),
        format="extxyz",
    )

    rng_vel = np.random.default_rng(43)
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=1500.0, rng=rng_vel, force_temp=True
    )
    Stationary(atoms)

    rng_md = np.random.default_rng(44)
    dyn = Langevin(
        atoms,
        timestep=2.0 * units.fs,
        temperature_K=1500.0,
        friction=0.01 / units.fs,
        fixcm=True,
        rng=rng_md,
    )

    for _ in range(args.warmup_steps):
        dyn.run(1)
    warmup_end_energy = float(atoms.get_potential_energy())
    warmup_end_temperature = float(atoms.get_temperature())
    print(
        f"after_warmup: E={warmup_end_energy:.6f} eV "
        f"T={warmup_end_temperature:.1f} K"
    )

    md_times: list[float] = []
    for _ in range(args.md_steps):
        step_start = time.perf_counter()
        dyn.run(1)
        md_times.append(time.perf_counter() - step_start)

    md_end_energy = float(atoms.get_potential_energy())
    md_end_temperature = float(atoms.get_temperature())
    md_end_fmax = fmax_from_forces(atoms.get_forces())
    print(
        f"after_md: E={md_end_energy:.6f} eV T={md_end_temperature:.1f} K "
        f"fmax={md_end_fmax:.4f} eV/A"
    )

    write(
        data_dir / "step2_after_md.extxyz",
        Atoms(
            symbols=atoms.get_chemical_symbols(),
            positions=atoms.positions.copy(),
            cell=atoms.cell.array.copy(),
            pbc=True,
        ),
        format="extxyz",
    )

    with (results_dir / "step2_md_timings.csv").open("w", encoding="utf-8") as handle:
        handle.write("step,seconds\n")
        for index, elapsed in enumerate(md_times, start=1):
            handle.write(f"{index},{elapsed:.9f}\n")

    relax_start = time.perf_counter()
    optimizer = LBFGS(atoms, logfile=None, maxstep=0.2)
    converged = bool(optimizer.run(fmax=0.01, steps=args.relax_steps))
    relax_seconds = time.perf_counter() - relax_start
    relax_fmax = fmax_from_forces(atoms.get_forces())
    relax_energy = float(atoms.get_potential_energy())
    relax_steps = int(optimizer.get_number_of_steps())
    print(
        f"relax: steps={relax_steps} converged={converged} "
        f"E={relax_energy:.6f} eV fmax={relax_fmax:.4f} eV/A "
        f"wall={relax_seconds:.3f} s"
    )

    write(
        data_dir / "step2_after_relax.extxyz",
        Atoms(
            symbols=atoms.get_chemical_symbols(),
            positions=atoms.positions.copy(),
            cell=atoms.cell.array.copy(),
            pbc=True,
        ),
        format="extxyz",
    )

    md_array = np.asarray(md_times, dtype=float)
    mean_seconds = float(md_array.mean())
    median_seconds = float(np.median(md_array))
    std_seconds = float(md_array.std(ddof=1)) if len(md_array) > 1 else 0.0
    ms_per_step = mean_seconds * 1000.0
    peak_rss = peak_rss_gb()
    total_seconds = time.perf_counter() - started

    projections = {
        "basis": "mean MD step wall time; excludes model load and relaxations",
        "2000_steps_seconds": project_seconds(ms_per_step, 2_000),
        "3000_steps_seconds": project_seconds(ms_per_step, 3_000),
        "5000_steps_seconds": project_seconds(ms_per_step, 5_000),
        "1000000_steps_seconds": project_seconds(ms_per_step, 1_000_000),
        "1000000_steps_days": project_seconds(ms_per_step, 1_000_000) / 86_400.0,
    }

    record = {
        "step": 2,
        "tag": args.tag,
        "model": {
            "label": MODEL_LABEL,
            "checkpoint_key": MODEL_KEY,
            "device": "cpu",
            "default_dtype": "float64",
            "model_load_seconds": model_load_seconds,
        },
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "torch_num_threads": torch.get_num_threads(),
            "thread_environment": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
            },
        },
        "composition": {
            "formula": "Cu46.3Zr46.3Al7.4",
            "counts": COMPOSITION,
            "n_atoms": len(SYMBOLS),
        },
        "cell": cell_details,
        "protocol": {
            "md_steps_timed": args.md_steps,
            "warmup_steps_excluded": args.warmup_steps,
            "timestep_fs": 2.0,
            "temperature_K": 1500.0,
            "friction_per_fs": 0.01,
            "langevin_fixcm": True,
            "lbfgs_max_steps": args.relax_steps,
            "lbfgs_fmax_eV_per_A": 0.01,
        },
        "initial_state": {
            "potential_energy_eV": initial_energy,
            "fmax_eV_per_A": initial_fmax,
        },
        "warmup_end": {
            "potential_energy_eV": warmup_end_energy,
            "temperature_K": warmup_end_temperature,
        },
        "md": {
            "steps": args.md_steps,
            "total_seconds": float(md_array.sum()),
            "mean_seconds_per_step": mean_seconds,
            "median_seconds_per_step": median_seconds,
            "std_seconds_per_step": std_seconds,
            "ms_per_step": ms_per_step,
            "steps_per_second": 1.0 / mean_seconds,
            "final_potential_energy_eV": md_end_energy,
            "final_temperature_K": md_end_temperature,
            "final_fmax_eV_per_A": md_end_fmax,
        },
        "relaxation": {
            "max_steps": args.relax_steps,
            "steps_taken": relax_steps,
            "converged": converged,
            "wall_seconds": relax_seconds,
            "final_potential_energy_eV": relax_energy,
            "final_fmax_eV_per_A": relax_fmax,
        },
        "memory": {
            "peak_rss_gb": peak_rss,
            "measurement": "Windows PeakWorkingSetSize",
        },
        "projections": projections,
        "total_benchmark_wall_seconds": total_seconds,
        "artifacts": {
            "initial_structure": "data/step2_initial_cell.extxyz",
            "after_md_structure": "data/step2_after_md.extxyz",
            "after_relax_structure": "data/step2_after_relax.extxyz",
            "md_timings": "results/step2_md_timings.csv",
            "benchmark_json": args.output,
        },
    }

    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=False, allow_nan=False)
        handle.write("\n")

    relative_out = out_path.relative_to(REPO_ROOT).as_posix()
    print(f"wrote {relative_out}")
    print(
        f"SUMMARY ms_per_step={ms_per_step:.3f} "
        f"relax_seconds={relax_seconds:.3f} "
        f"peak_rss_gb={peak_rss:.3f} "
        f"projected_2000_s={projections['2000_steps_seconds']:.1f} "
        f"projected_5000_s={projections['5000_steps_seconds']:.1f} "
        f"projected_1e6_days={projections['1000000_steps_days']:.2f}"
    )


if __name__ == "__main__":
    main()
