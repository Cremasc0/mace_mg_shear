# Pilot report — Cu-Zr-Al glass stiffness under strain relaxation

**Scope:** feasibility and effect-size pilot with `mace-omat-0-medium` (CPU, `float64`, 6 threads). This is **not** a replication of arXiv:2611.34156, and it makes **no experimental comparison** and **no causal claim** about that work.

> **Tight-tolerance follow-up:** [`CONVERGENCE_CHECK.md`](CONVERGENCE_CHECK.md) re-ran the saved p0 glass at `fmax <= 0.001 eV/Å`. The earlier 0.002→0.005 relaxed-G gap collapses from **3.760 GPa to 0.234 GPa**, so the loose-tolerance strain dependence in this report was dominated by the 0.005 eV/Å stopping tolerance. The fixed-atom values and the large fixed→relaxed softening remain.

## Headline

At ε = 0.002, relaxing atomic positions lowers the shear modulus from **42.24 GPa to 25.98 GPa** (**-38.49%**), while B changes from 113.77 to 109.46 GPa (**-3.79%**).

At ε = 0.005, G falls from **42.25 to 22.22 GPa** (**-47.39%**), while B changes from 113.79 to 109.31 GPa (**-3.94%**).

The effect is therefore large and predominantly shear-like: atomic relaxation at fixed cell reduces G much more strongly than B. The unloading returns are small (≤0.0006 meV/atom and ≤0.021 Å), so this pilot finds no irreversible plastic signature at these two small strains. These are single-glass, single-quench results.

The pilot uses one 108-atom Cu46.3Zr46.3Al7.4 glass, starting from `data/step2_after_md.extxyz` at 7.0 g/cm³. The 2,500-step quench is intentionally fast (6.8e14 K/s); it is a pilot schedule, not an experimentally representative cooling rate.

## Quench and zero-pressure state

| Stage | Steps | Simulated time | Temperature | Wall time (s) |
|---|---:|---:|---:|---:|
| Melt | 750 | 1.50 ps | 2000 K setpoint (mean 2054 K) | 1722.19 |
| Linear quench | 1250 | 2.50 ps | 2000→300 K setpoint (mean 1223 K) | 2731.26 |
| 300 K equilibration | 500 | 1.00 ps | 300 K setpoint (mean 315 K) | 1277.45 |
| **Total** | **2500** | **5.00 ps** | — | **5739.12** |

- Timestep **2.0 fs**; Langevin NVT; friction **0.01 fs⁻¹**; velocity and MD seeds 45/46.
- Quench rate: **6.800e+14 K/s** nominal (6.8e14 K/s). The 1,250-step ramp decrements by 1.36 K per step; its last setpoint is 301.36 K, followed by the 500-step 300 K hold.
- Density after quench: **7.0000 g/cm³**; after p0 relaxation: **6.9531 g/cm³**.
- p0 relaxation: `FrechetCellFilter` + LBFGS, **360 steps**, converged = True, fmax = 0.00492 eV/Å, wall = 847.59 s.
- Maximum residual stress component: **0.0132 GPa** (target < 0.05 GPa); pressure = -0.0106 GPa.

## Non-crystallinity check on `glass_p0.extxyz`

| Check | Result |
|---|---:|
| First RDF peak | r = 2.675 Å, g = 3.33 |
| First-peak FWHM | 0.516 Å |
| Second RDF peak | r = 3.025 Å, g = 2.55 |
| Max g(r) beyond 5 Å | 1.409 |
| Strong peaks beyond 5 Å | 0 |
| Nearest-neighbour cutoff | 3.625 Å |
| Mean coordination | 12.17 ± 1.48 |
| Mean nearest-neighbour distance | 2.579 Å |

The all-atom RDF is broad (first-peak FWHM 0.516 Å), lacks strong peaks beyond 5 Å, and gives a mean coordination of 12.17, consistent with an amorphous structure. The strong-peak criterion is g ≥ 1.5 and prominence ≥ 0.25 beyond 5 Å; the observed maximum is g = 1.409. This is a structural check, not a full diffraction or crystallinity proof.

## Elastic moduli: fixed-atom vs relaxed-atom

Fixed-atom (affine) boxes scale the cell and fractional coordinates and read the stress immediately. Relaxed-atom (non-affine) boxes relax atomic positions at fixed cell before reading the stress. Moduli are Voigt-Reuss-Hill averages of the symmetrized 6×6 tensor.

| Quantity | ε=0.002 fixed | ε=0.002 relaxed | ε=0.005 fixed | ε=0.005 relaxed |
|---|---:|---:|---:|---:|
| B (GPa) | 113.774 | 109.463 | 113.791 | 109.306 |
| G (GPa) | 42.243 | 25.984 | 42.245 | 22.224 |
| B/G | 2.693 | 4.213 | 2.694 | 4.918 |
| ν | 0.335 | 0.390 | 0.335 | 0.405 |
| E (GPa) | 112.771 | 72.235 | 112.780 | 62.439 |

| Strain ε | ΔG (%) | ΔB (%) |
|---:|---:|---:|
| 0.002 | -38.49 | -3.79 |
| 0.005 | -47.39 | -3.94 |

Negative ΔG/ΔB means the relaxed-atom modulus is lower than the fixed-atom value.

### Strain linearity

The fixed-atom response is effectively linear between the two amplitudes: B changes by only 0.017 GPa and G by 0.003 GPa. The relaxed response is not: G decreases by 3.760 GPa from ε=0.002 to ε=0.005. The two amplitudes should therefore not be treated as a single linear modulus.

### Selected tensor components (GPa)

| Strain ε | Method | C11 | C22 | C33 | C44 | C55 | C66 | Max asymmetry |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.002 | fixed | 173.51 | 173.27 | 173.77 | 44.36 | 37.93 | 40.53 | 0.010 |
| 0.002 | relaxed | 152.48 | 147.02 | 139.49 | 31.10 | 22.09 | 24.57 | 2.031 |
| 0.005 | fixed | 173.52 | 173.29 | 173.81 | 44.36 | 37.93 | 40.53 | 0.018 |
| 0.005 | relaxed | 147.59 | 143.95 | 136.06 | 23.27 | 20.69 | 20.45 | 0.944 |

Full raw and symmetrized 6×6 tensors are in `results/pilot_results.json`.

## Unloading reversibility

For every relaxed-atom strained box, fractional coordinates were mapped back to the p0 cell, the atoms were re-relaxed, and the return energy and displacement were compared with the starting p0 glass.

| Strain ε | max abs ΔE_return (meV/atom) | max displacement (Å) | Relaxed boxes |
|---:|---:|---:|---:|
| 0.002 | 0.0005 | 0.0066 | 12 |
| 0.005 | 0.0005 | 0.0207 | 12 |

The return energies and displacements are small, consistent with reversible non-affine relaxation at these strains. This is not a general proof against STZ activity at larger strains or in other quench histories.

## Wall-clock runtimes (exact measured values)

| Stage | Wall time (s) | Wall time (h) |
|---|---:|---:|
| Quench (2,500 MD steps) | 5739.12 | 1.594 |
| p0 cell+position relaxation | 847.59 | 0.235 |
| ε=0.002 fixed boxes | 22.97 | 0.006 |
| ε=0.002 relaxed boxes | 192.75 | 0.054 |
| ε=0.002 unloading boxes | 128.46 | 0.036 |
| ε=0.002 combined | 344.18 | 0.096 |
| ε=0.005 fixed boxes | 30.22 | 0.008 |
| ε=0.005 relaxed boxes | 798.23 | 0.222 |
| ε=0.005 unloading boxes | 652.83 | 0.181 |
| ε=0.005 combined | 1481.28 | 0.411 |
| **Elastic+unloading total** | **1825.46** | **0.507** |
| **Sum of measured stages** | **8412.17** | **2.337** |

## Box convergence and caveats

All relaxed and unloaded boxes used LBFGS with a 200-step cap and `fmax <= 0.005 eV/Å`; the initial p0 relaxation used a 500-step cap.

No box hit its LBFGS step cap; all 48 relaxed/unloaded boxes converged, with maximum final fmax = 0.00494 eV/Å.

The largest raw-tensor asymmetry after central differences is 2.031 GPa; the reported moduli use the symmetrized tensor.

Limitations of this pilot:

- One 108-atom glass, one quench history, and one p0 configuration; there is no ensemble or composition average, so the numerical effect sizes are not population estimates.
- The 6.8e14 K/s quench is far faster than laboratory cooling and is not a replication of any literature protocol.
- The finite-difference amplitudes 0.002 and 0.005 probe a secant stiffness, not the infinitesimal elastic limit; the relaxed values include local non-affine atomic relaxation at fixed cell.
- The fixed-vs-relaxed comparison is a controlled definitional comparison on the same glass; it does not identify a microscopic mechanism or make a causal claim about arXiv:2611.34156.

## Artifacts

- [`data/structures/glass_quenched.extxyz`](data/structures/glass_quenched.extxyz) — quenched glass checkpoint.
- [`data/structures/glass_p0.extxyz`](data/structures/glass_p0.extxyz) — zero-pressure glass checkpoint.
- [`results/pilot_results.json`](results/pilot_results.json) — full tensors, per-box results, and runtimes.
- [`results/glass_p0_rdf.csv`](results/glass_p0_rdf.csv), [`results/glass_p0_rdf.png`](results/glass_p0_rdf.png) — RDF.
- [`results/glass_p0_nearest_neighbor.csv`](results/glass_p0_nearest_neighbor.csv) — per-atom NN summary.
- [`results/elastic_work/`](results/elastic_work/) — per-box checkpoints.

**STOP.** This pilot does not compare with experiment and does not claim a root cause for arXiv:2611.34156.
