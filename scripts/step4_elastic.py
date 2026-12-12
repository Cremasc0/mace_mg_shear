"""Steps 4 and 5: zero-pressure glass, elastic tensor, and unloading checks.

Pipeline:
  * relax cell + positions of the quenched glass with FrechetCellFilter + LBFGS
    (max 500 steps, fmax <= 0.005 eV/A), checkpoint data/structures/glass_p0.extxyz
  * summarize non-crystallinity of glass_p0 with an all-atom RDF and
    nearest-neighbour statistics
  * for strain 0.002 and 0.005, apply all six Voigt modes at +/- strain:
      - fixed-atom (affine) stress
      - relaxed-atom stress after cell-fixed LBFGS (max 200 steps)
      - unload fractional coordinates to the p0 cell, re-relax (max 200 steps),
        and record energy/displacement return metrics
  * write results/pilot_results.json with the full 6x6 tensors and VRH moduli

Every strained/unloaded box is checkpointed so an interrupted run resumes
without repeating completed work or the melt-quench.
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
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.optimize import LBFGS

torch.set_num_threads(6)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_LABEL = "mace-omat-0-medium"
MODEL_KEY = "medium-omat-0"
AMU_G = 1.66053906660e-24
GPA_PER_EV_A3 = 160.21766208
N_ATOMS = 108

MODE_NAMES = ["xx", "yy", "zz", "yz", "xz", "xy"]
MODES: list[tuple[str, np.ndarray]] = []
for _axis in range(3):
    _basis = np.zeros((3, 3))
    _basis[_axis, _axis] = 1.0
    MODES.append((MODE_NAMES[_axis], _basis))
for _i, _j, _name in ((1, 2, "yz"), (0, 2, "xz"), (0, 1, "xy")):
    _basis = np.zeros((3, 3))
    _basis[_i, _j] = 0.5
    _basis[_j, _i] = 0.5
    MODES.append((_name, _basis))

SIGNS = [("plus", 1.0), ("minus", -1.0)]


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


def stress_gpa(atoms: Atoms) -> np.ndarray:
    return np.asarray(atoms.get_stress(voigt=True), dtype=float) * GPA_PER_EV_A3


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def relax_p0(calc, p0_path: Path, summary_path: Path, force: bool = False) -> dict:
    if summary_path.exists() and p0_path.exists() and not force:
        print(f"p0 checkpoint exists: {p0_path.relative_to(REPO_ROOT).as_posix()}")
        return load_json(summary_path)

    quenched_path = REPO_ROOT / "data/structures/glass_quenched.extxyz"
    if not quenched_path.exists():
        raise FileNotFoundError(quenched_path.relative_to(REPO_ROOT).as_posix())

    atoms = read(quenched_path)
    atoms.pbc = True
    if len(atoms) != N_ATOMS:
        raise ValueError(f"expected {N_ATOMS} atoms, got {len(atoms)}")
    calc.reset()
    atoms.calc = calc

    initial_energy = float(atoms.get_potential_energy())
    initial_stress = stress_gpa(atoms)
    initial_fmax = fmax_from_forces(atoms.get_forces())

    filter_obj = FrechetCellFilter(atoms)
    optimizer = LBFGS(filter_obj, logfile=None, maxstep=0.2)
    start = time.perf_counter()
    converged = bool(optimizer.run(fmax=0.005, steps=500))
    wall_seconds = time.perf_counter() - start
    steps = int(optimizer.get_number_of_steps())

    final_energy = float(atoms.get_potential_energy())
    final_forces = atoms.get_forces()
    final_fmax = fmax_from_forces(final_forces)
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

    p0 = clean_copy(atoms)
    p0.info["density_g_cm3"] = density_g_cm3(atoms)
    p0.info["max_abs_stress_GPa"] = max_abs_stress
    p0.info["pressure_GPa"] = pressure
    write(p0_path, p0, format="extxyz")

    summary = {
        "step": "4a",
        "input_structure": "data/structures/glass_quenched.extxyz",
        "output_structure": p0_path.relative_to(REPO_ROOT).as_posix(),
        "method": "FrechetCellFilter + LBFGS",
        "max_steps": 500,
        "fmax_target_eV_per_A": 0.005,
        "steps_taken": steps,
        "converged": converged,
        "cap_hit": bool(steps >= 500 and not converged),
        "wall_seconds": wall_seconds,
        "initial_state": {
            "potential_energy_eV": initial_energy,
            "fmax_eV_per_A": initial_fmax,
            "stress_voigt_GPa": initial_stress.tolist(),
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
        f"p0: steps={steps} converged={converged} fmax={final_fmax:.5f} "
        f"max|stress|={max_abs_stress:.5f} GPa wall={wall_seconds:.2f} s",
        flush=True,
    )
    return summary


def analyze_rdf(
    p0_path: Path,
    rdf_csv: Path,
    nn_csv: Path,
    plot_path: Path,
    summary_path: Path,
) -> dict:
    if summary_path.exists() and rdf_csv.exists() and nn_csv.exists():
        print(f"RDF checkpoint exists: {summary_path.relative_to(REPO_ROOT).as_posix()}")
        return load_json(summary_path)

    from scipy.signal import find_peaks, peak_widths

    atoms = read(p0_path)
    positions = atoms.positions
    n_atoms = len(atoms)
    volume = float(atoms.get_volume())
    rho = n_atoms / volume
    distances = atoms.get_all_distances(mic=True)
    upper = np.triu_indices(n_atoms, 1)
    pair_distances = distances[upper]

    min_cell_length = float(np.min(atoms.cell.lengths()))
    r_max = min(8.0, 0.49 * min_cell_length)
    r_min = 0.5
    dr = 0.05
    n_bins = int(np.floor((r_max - r_min) / dr))
    edges = r_min + np.arange(n_bins + 1) * dr
    counts, _ = np.histogram(pair_distances, bins=edges)
    r_centers = 0.5 * (edges[:-1] + edges[1:])
    shell_volume = 4.0 * np.pi * r_centers**2 * dr
    g_r = 2.0 * counts / (n_atoms * rho * shell_volume)
    rdf_data = np.column_stack([r_centers, g_r])
    np.savetxt(
        rdf_csv,
        rdf_data,
        delimiter=",",
        header="r_A,g_r",
        comments="",
        fmt="%.8f",
    )

    peaks, properties = find_peaks(g_r, prominence=0.05)
    peaks = peaks[(r_centers[peaks] >= 2.0) & (r_centers[peaks] <= r_max)]
    if len(peaks) == 0:
        raise RuntimeError("no RDF peak found above 2 A")
    first_peak = int(peaks[0])
    first_peak_r = float(r_centers[first_peak])
    first_peak_g = float(g_r[first_peak])

    minima, _ = find_peaks(-g_r)
    candidate_minima = minima[
        (r_centers[minima] > first_peak_r + 0.5)
        & (r_centers[minima] < first_peak_r + 1.3)
    ]
    if len(candidate_minima):
        cutoff = float(r_centers[candidate_minima[np.argmin(g_r[candidate_minima])]])
    else:
        cutoff = 3.6
    if not (3.0 <= cutoff <= 4.5):
        cutoff = 3.6

    try:
        widths, _, _, _ = peak_widths(g_r, [first_peak], rel_height=0.5)
        first_peak_fwhm = float(widths[0] * dr)
    except Exception:
        first_peak_fwhm = None

    second_peak_r = None
    second_peak_g = None
    if len(peaks) > 1:
        second_peak_r = float(r_centers[peaks[1]])
        second_peak_g = float(g_r[peaks[1]])

    far_mask = r_centers > 5.0
    far_g = g_r[far_mask]
    far_peaks, _ = find_peaks(g_r, prominence=0.25, height=1.5)
    far_sharp = [
        float(r_centers[index])
        for index in far_peaks
        if r_centers[index] > 5.0
    ]

    neighbor_mask = distances <= cutoff
    np.fill_diagonal(neighbor_mask, False)
    coordination = neighbor_mask.sum(axis=1)
    nearest_distances = np.where(neighbor_mask, distances, np.inf).min(axis=1)
    symbols = np.asarray(atoms.get_chemical_symbols())
    with nn_csv.open("w", encoding="utf-8") as handle:
        handle.write("atom_index,symbol,coordination,mean_neighbor_distance_A,nearest_distance_A\n")
        for index in range(n_atoms):
            handle.write(
                f"{index},{symbols[index]},{int(coordination[index])},"
                f"{float(distances[index][neighbor_mask[index]].mean()):.8f},"
                f"{float(nearest_distances[index]):.8f}\n"
            )

    summary = {
        "step": "4b",
        "structure": p0_path.relative_to(REPO_ROOT).as_posix(),
        "n_atoms": n_atoms,
        "density_g_cm3": density_g_cm3(atoms),
        "rdf": {
            "r_range_A": [r_min, r_max],
            "bin_width_A": dr,
            "first_peak_r_A": first_peak_r,
            "first_peak_g": first_peak_g,
            "first_peak_fwhm_A": first_peak_fwhm,
            "second_peak_r_A": second_peak_r,
            "second_peak_g": second_peak_g,
            "max_g_beyond_5A": float(np.max(far_g)) if len(far_g) else None,
            "std_g_beyond_5A": float(np.std(far_g)) if len(far_g) else None,
            "sharp_peak_positions_beyond_5A": far_sharp,
            "sharp_peak_criteria": "g >= 1.5 and prominence >= 0.25 beyond 5 A",
            "no_sharp_crystal_peaks": bool(len(far_sharp) == 0),
            "csv": rdf_csv.relative_to(REPO_ROOT).as_posix(),
            "plot": plot_path.relative_to(REPO_ROOT).as_posix(),
        },
        "nearest_neighbor": {
            "cutoff_A": cutoff,
            "mean_coordination": float(coordination.mean()),
            "std_coordination": float(coordination.std(ddof=1)),
            "min_coordination": int(coordination.min()),
            "max_coordination": int(coordination.max()),
            "mean_nearest_distance_A": float(nearest_distances.mean()),
            "csv": nn_csv.relative_to(REPO_ROOT).as_posix(),
        },
    }
    save_json(summary_path, summary)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=160)
    ax.plot(r_centers, g_r, color="#1f4e79", lw=1.4)
    ax.axhline(1.0, color="0.55", lw=0.8, ls=":")
    ax.axvline(cutoff, color="#c55a11", lw=0.9, ls="--", label=f"NN cutoff {cutoff:.2f} A")
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.set_xlim(r_min, r_max)
    ax.set_ylim(0.0, max(1.05, float(np.max(g_r)) * 1.08))
    ax.set_title("All-atom RDF of the zero-pressure Cu-Zr-Al glass")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path)
    plt.close(fig)
    fwhm_text = "not resolved" if first_peak_fwhm is None else f"{first_peak_fwhm:.3f} A"
    print(
        f"RDF: first peak r={first_peak_r:.3f} A g={first_peak_g:.3f} "
        f"FWHM={fwhm_text} cutoff={cutoff:.3f} A "
        f"coordination={coordination.mean():.2f}",
        flush=True,
    )
    return summary


def deformed_atoms(atoms0: Atoms, basis: np.ndarray, strain: float) -> Atoms:
    deformation = np.eye(3) + strain * basis
    cell = atoms0.cell.array @ deformation.T
    fractional = atoms0.get_scaled_positions(wrap=False)
    positions = fractional @ cell
    return Atoms(
        symbols=atoms0.get_chemical_symbols(),
        positions=positions,
        cell=cell,
        pbc=True,
    )


def box_id(strain: float, kind: str, mode_index: int, sign_label: str) -> str:
    return f"eps_{strain:.3f}_{kind}_m{mode_index}_{sign_label}"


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
    converged = bool(optimizer.run(fmax=0.005, steps=200))
    wall_seconds = time.perf_counter() - start
    steps = int(optimizer.get_number_of_steps())
    stress = stress_gpa(box)
    energy = float(box.get_potential_energy())
    forces = box.get_forces()
    final_fmax = fmax_from_forces(forces)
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
        "max_steps": 200,
        "fmax_target_eV_per_A": 0.005,
        "steps_taken": steps,
        "converged": converged,
        "cap_hit": bool(steps >= 200 and not converged),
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
) -> dict:
    path = work_dir / f"{box_id(strain, 'unload', mode_index, sign_label)}.json"
    structure_path = structure_dir / f"{box_id(strain, 'unload', mode_index, sign_label)}.extxyz"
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
    converged = bool(optimizer.run(fmax=0.005, steps=200))
    wall_seconds = time.perf_counter() - start
    steps = int(optimizer.get_number_of_steps())
    energy = float(box.get_potential_energy())
    forces = box.get_forces()
    final_fmax = fmax_from_forces(forces)
    stress = stress_gpa(box)

    delta_fractional = (box.positions - atoms0.positions) @ np.linalg.inv(cell0)
    delta_fractional -= np.round(delta_fractional)
    displacement = np.linalg.norm(delta_fractional @ cell0, axis=1)
    delta_energy = (energy - energy0) / len(atoms0) * 1000.0

    unloaded = clean_copy(box)
    structure_path.parent.mkdir(parents=True, exist_ok=True)
    write(structure_path, unloaded, format="extxyz")
    record = {
        "kind": "unload",
        "strain": strain,
        "mode": MODE_NAMES[mode_index],
        "mode_index": mode_index,
        "sign": sign_label,
        "max_steps": 200,
        "fmax_target_eV_per_A": 0.005,
        "steps_taken": steps,
        "converged": converged,
        "cap_hit": bool(steps >= 200 and not converged),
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


def vrh_moduli(tensor: np.ndarray) -> dict:
    symmetric = 0.5 * (tensor + tensor.T)
    c11, c22, c33 = symmetric[0, 0], symmetric[1, 1], symmetric[2, 2]
    c12, c13, c23 = symmetric[0, 1], symmetric[0, 2], symmetric[1, 2]
    c44, c55, c66 = symmetric[3, 3], symmetric[4, 4], symmetric[5, 5]

    b_voigt = (c11 + c22 + c33 + 2.0 * (c12 + c13 + c23)) / 9.0
    g_voigt = (
        c11
        + c22
        + c33
        - (c12 + c13 + c23)
        + 3.0 * (c44 + c55 + c66)
    ) / 15.0

    compliance = np.linalg.inv(symmetric)
    s11, s22, s33 = compliance[0, 0], compliance[1, 1], compliance[2, 2]
    s12, s13, s23 = compliance[0, 1], compliance[0, 2], compliance[1, 2]
    s44, s55, s66 = compliance[3, 3], compliance[4, 4], compliance[5, 5]
    b_reuss = 1.0 / (s11 + s22 + s33 + 2.0 * (s12 + s13 + s23))
    g_reuss = 15.0 / (
        4.0 * (s11 + s22 + s33)
        - 4.0 * (s12 + s13 + s23)
        + 3.0 * (s44 + s55 + s66)
    )

    b_hill = 0.5 * (b_voigt + b_reuss)
    g_hill = 0.5 * (g_voigt + g_reuss)
    poisson = (3.0 * b_hill - 2.0 * g_hill) / (2.0 * (3.0 * b_hill + g_hill))
    young = 9.0 * b_hill * g_hill / (3.0 * b_hill + g_hill)
    eigenvalues = np.linalg.eigvalsh(symmetric)
    return {
        "tensor_symmetric_GPa": symmetric.tolist(),
        "max_asymmetry_GPa": float(np.max(np.abs(tensor - tensor.T))),
        "B_Voigt_GPa": float(b_voigt),
        "G_Voigt_GPa": float(g_voigt),
        "B_Reuss_GPa": float(b_reuss),
        "G_Reuss_GPa": float(g_reuss),
        "B_GPa": float(b_hill),
        "G_GPa": float(g_hill),
        "B_over_G": float(b_hill / g_hill),
        "poisson_ratio": float(poisson),
        "Youngs_modulus_GPa": float(young),
        "min_eigenvalue_GPa": float(eigenvalues.min()),
        "max_eigenvalue_GPa": float(eigenvalues.max()),
        "positive_definite": bool(eigenvalues.min() > 0.0),
    }


def assemble(
    calc,
    atoms0: Atoms,
    energy0: float,
    strain_values: list[float],
    work_dir: Path,
    structure_dir: Path,
) -> dict:
    output: dict = {}
    all_capped: list[dict] = []
    total_elastic_wall = 0.0

    for strain in strain_values:
        fixed_records: dict[tuple[int, str], dict] = {}
        relaxed_records: dict[tuple[int, str], dict] = {}
        unload_records: dict[tuple[int, str], dict] = {}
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
                )
                fixed_records[(mode_index, sign_label)] = fixed
                relaxed_records[(mode_index, sign_label)] = relaxed
                unload_records[(mode_index, sign_label)] = unload
                total_elastic_wall += (
                    fixed["wall_seconds"] + relaxed["wall_seconds"] + unload["wall_seconds"]
                )
                if relaxed["cap_hit"]:
                    all_capped.append(
                        {
                            "strain": strain,
                            "box": box_id(strain, "relaxed", mode_index, sign_label),
                            "steps": relaxed["steps_taken"],
                            "final_fmax_eV_per_A": relaxed["final_fmax_eV_per_A"],
                        }
                    )
                if unload["cap_hit"]:
                    all_capped.append(
                        {
                            "strain": strain,
                            "box": box_id(strain, "unload", mode_index, sign_label),
                            "steps": unload["steps_taken"],
                            "final_fmax_eV_per_A": unload["final_fmax_eV_per_A"],
                        }
                    )
                print(
                    f"eps={strain:.3f} mode={MODE_NAMES[mode_index]} {sign_label} "
                    f"fixed={fixed['wall_seconds']:.2f}s "
                    f"relaxed={relaxed['steps_taken']}st/{relaxed['final_fmax_eV_per_A']:.4f}/"
                    f"{relaxed['wall_seconds']:.1f}s "
                    f"unload={unload['steps_taken']}st/{unload['final_fmax_eV_per_A']:.4f}/"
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

        max_unload_delta_e = max(
            record["abs_delta_energy_meV_per_atom"] for record in unload_records.values()
        )
        max_unload_displacement = max(
            record["max_displacement_A"] for record in unload_records.values()
        )
        fixed_wall = sum(record["wall_seconds"] for record in fixed_records.values())
        relaxed_wall = sum(record["wall_seconds"] for record in relaxed_records.values())
        unload_wall = sum(record["wall_seconds"] for record in unload_records.values())

        output[f"{strain:.3f}"] = {
            "strain": strain,
            "C_fixed_raw_GPa": c_fixed.tolist(),
            "C_relaxed_raw_GPa": c_relaxed.tolist(),
            "fixed": moduli_fixed,
            "relaxed": moduli_relaxed,
            "delta_G_percent": float(delta_g),
            "delta_B_percent": float(delta_b),
            "max_unloading_abs_delta_energy_meV_per_atom": float(max_unload_delta_e),
            "max_unloading_displacement_A": float(max_unload_displacement),
            "wall_seconds": {
                "fixed": float(fixed_wall),
                "relaxed": float(relaxed_wall),
                "unload": float(unload_wall),
                "total": float(fixed_wall + relaxed_wall + unload_wall),
            },
            "boxes": {
                "fixed": {f"m{mode_index}_{sign_label}": record for (mode_index, sign_label), record in fixed_records.items()},
                "relaxed": {f"m{mode_index}_{sign_label}": record for (mode_index, sign_label), record in relaxed_records.items()},
                "unload": {f"m{mode_index}_{sign_label}": record for (mode_index, sign_label), record in unload_records.items()},
            },
        }

    return {
        "strain_values": strain_values,
        "results": output,
        "capped_boxes": all_capped,
        "total_elastic_wall_seconds": total_elastic_wall,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "p0", "elastic"], default="all")
    parser.add_argument("--force-p0", action="store_true")
    parser.add_argument(
        "--strains", nargs="+", type=float, default=[0.002, 0.005]
    )
    parser.add_argument("--output", default="results/pilot_results.json")
    args = parser.parse_args()

    started = time.perf_counter()
    p0_path = REPO_ROOT / "data/structures/glass_p0.extxyz"
    p0_summary_path = REPO_ROOT / "results/step4_p0_summary.json"
    rdf_csv = REPO_ROOT / "results/glass_p0_rdf.csv"
    nn_csv = REPO_ROOT / "results/glass_p0_nearest_neighbor.csv"
    rdf_plot = REPO_ROOT / "results/glass_p0_rdf.png"
    rdf_summary_path = REPO_ROOT / "results/step4_rdf_summary.json"
    work_dir = REPO_ROOT / "results/elastic_work"
    structure_dir = REPO_ROOT / "data/structures/elastic"
    work_dir.mkdir(parents=True, exist_ok=True)
    structure_dir.mkdir(parents=True, exist_ok=True)

    print(f"model_label={MODEL_LABEL}")
    print(f"stage={args.stage}")
    load_start = time.perf_counter()
    from mace.calculators import mace_mp

    calc = mace_mp(model=MODEL_KEY, device="cpu", default_dtype="float64")
    model_load_seconds = time.perf_counter() - load_start

    p0_summary = relax_p0(
        calc, p0_path, p0_summary_path, force=args.force_p0
    )
    rdf_summary = analyze_rdf(
        p0_path, rdf_csv, nn_csv, rdf_plot, rdf_summary_path
    )

    if args.stage == "p0":
        print(f"p0 stage complete; wall_seconds={time.perf_counter() - started:.3f}")
        return

    atoms0 = read(p0_path)
    atoms0.pbc = True
    calc.reset()
    atoms0.calc = calc
    energy0 = float(atoms0.get_potential_energy())
    if not p0_summary["final_state"]["residual_stress_ok"]:
        print(
            "WARNING: p0 max residual stress is "
            f"{p0_summary['final_state']['max_abs_stress_GPa']:.5f} GPa "
            "(target < 0.05 GPa)"
        )

    elastic = assemble(
        calc, atoms0, energy0, args.strains, work_dir, structure_dir
    )

    step3_summary = load_json(REPO_ROOT / "results/step3_quench_summary.json")
    pilot = {
        "pilot": {
            "name": "Cu-Zr-Al glass shear-stiffness feasibility pilot",
            "model": MODEL_LABEL,
            "scope": "Steps 3-6 only; not a replication of arXiv:2611.34156; no experimental comparison",
        },
        "model": {
            "label": MODEL_LABEL,
            "checkpoint_key": MODEL_KEY,
            "device": "cpu",
            "default_dtype": "float64",
            "model_load_seconds": model_load_seconds,
        },
        "step3_quench": step3_summary,
        "step4_p0": p0_summary,
        "non_crystallinity": rdf_summary,
        "elastic": elastic,
        "total_wall_seconds": time.perf_counter() - started,
        "artifacts": {
            "glass_quenched": "data/structures/glass_quenched.extxyz",
            "glass_p0": "data/structures/glass_p0.extxyz",
            "p0_summary": "results/step4_p0_summary.json",
            "rdf_csv": "results/glass_p0_rdf.csv",
            "rdf_plot": "results/glass_p0_rdf.png",
            "nearest_neighbor_csv": "results/glass_p0_nearest_neighbor.csv",
            "elastic_work": "results/elastic_work",
            "pilot_results": args.output,
        },
    }
    save_json(REPO_ROOT / args.output, pilot)
    print(f"wrote {args.output}")
    print(f"total_elastic_wall_seconds={elastic['total_elastic_wall_seconds']:.1f}")
    print(f"total_wall_seconds={pilot['total_wall_seconds']:.1f}")


if __name__ == "__main__":
    main()
