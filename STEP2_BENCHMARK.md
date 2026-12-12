# Step 2 benchmark — `mace-omat-0-medium` on CPU

**Status: Step 2 complete.** Steps 3–6 were subsequently approved and
executed; see [`PILOT_REPORT.md`](PILOT_REPORT.md).

This is a feasibility and timing pilot only. It is not a replication of
arXiv:2611.34156 and makes no experimental comparison.

## Environment

| Item | Value |
|---|---|
| Isolated environment | `.venv_mace` (Python 3.11.18) |
| Model | `mace-omat-0-medium` (package key `medium-omat-0`) |
| Device / dtype | `cpu` / `float64` |
| PyTorch | 2.15.0+cpu |
| ASE | 3.30.0 |
| MACE | mace-torch 0.3.17 |
| NumPy / SciPy | 2.4.6 / 1.17.1 |
| Thread pinning | `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=6`; `torch.set_num_threads(6)` |
| Host CPU | 13th Gen Intel Core i7-1355U (10 cores / 12 threads) |
| Model load time | 3.92 s (cached checkpoint) |

Exact pins are in [`requirements-step2.txt`](requirements-step2.txt).

## Cell construction

- 108 atoms: 50 Cu, 50 Zr, 8 Al (`Cu46.3Zr46.3Al7.4`).
- Cubic cell from seed 42, target density 7.0 g/cm³.
- `L = 12.357159 Å`, `V = 1886.930 Å³`, density `7.000 g/cm³`.
- Initial minimum pair distance `2.700 Å` (requirement: `>= 2.2 Å`), obtained
  with a 92-iteration harmonic soft-sphere push-off (`σ = 2.70 Å`,
  `k = 5 eV/Å²`, converged).
- Independent re-read of `data/step2_initial_cell.extxyz` confirms 108 atoms,
  cubic `L = 12.357159 Å`, density 7.000 g/cm³, minimum distance 2.700 Å.

The 2.70 Å soft-sphere diameter was chosen so the required 2.2 Å floor is met
with margin while avoiding a harsh, high-force random start. No MACE
pre-relaxation was applied before the timed MD.

## Protocol actually run

1. Maxwell-Boltzmann velocities at 1500 K (seed 43), center-of-mass motion
   removed.
2. Langevin NVT, `dt = 2 fs`, `T = 1500 K`, friction `0.01 fs⁻¹`,
   `fixcm=True`, RNG seed 44.
3. 5 warm-up MD steps, excluded from timing.
4. 100 timed MD steps.
5. One LBFGS atomic relaxation of the final MD snapshot, cell fixed, up to
   50 steps or `fmax <= 0.01 eV/Å`.

## Timing and memory result

| Measurement | Value |
|---|---:|
| MD wall time, 100 steps | 192.519 s |
| **Mean MD cost** | **1925.19 ms/step** |
| Median MD cost | 1908.01 ms/step |
| MD cost standard deviation | 85.85 ms |
| Min / max step | 1774.31 / 2409.93 ms |
| Throughput | 0.519 MD steps/s |
| First-5 / last-5 mean | 1904.30 / 1889.20 ms |
| LBFGS relaxation wall time | **93.925 s** (50 steps; 1.88 s/step) |
| Peak RSS | **1.560 GB** |
| Total benchmark wall time | 303.02 s (5.05 min) |

The first-5 vs last-5 means differ by ~0.8%, so the per-step cost is stable
across the timed window.

### Projected wall-clock time

Projections use the mean MD cost only. They exclude model load, structure
generation, and any LBFGS relaxations. At `dt = 2 fs`, 2,000 / 3,000 / 5,000
/ 10⁶ steps correspond to 4 / 6 / 10 ps / 2 ns of simulated time.

| Quench length | Projected wall time |
|---:|---:|
| 2,000 steps | 64.2 min (1.07 h) |
| 3,000 steps | 96.3 min (1.60 h) |
| 5,000 steps | 160.4 min (2.67 h) |
| 1,000,000 steps | 22.28 days (534.8 h) |

**Feasibility reading:** a 2,000–5,000-step short quench is practical on this
CPU (roughly 1–3 h of MD per glass). A 10⁶-step quench is not practical here:
it projects to about 22 days of pure MD, before relaxations.

## Caveats from this run

- **The 5 warm-up steps are not equilibration.** During the 100 timed steps the
  instantaneous temperature rose from 1582 K to 1764 K and the potential energy
  fell by 13.36 eV, while `fmax` remained about 4.2 eV/Å. The random
  soft-sphere cell is still structurally relaxing even though the thermostat is
  set to 1500 K. This does not invalidate the per-step cost measurement, but it
  means this is not an equilibrated 1500 K liquid. Step 3's explicit 2000 K melt
  is still required.
- **The LBFGS relaxation did not converge** within the 50-step cap: final
  `fmax = 0.350 eV/Å` (target 0.01). The reported 93.9 s is the cost of a
  capped 50-step relaxation, not a converged one.
- The peak-RSS value is the Windows `PeakWorkingSetSize` of the benchmark
  process, reported in binary GB.
- Single timing run, no repetition; this is a pilot, not a performance
  benchmark.

## Artifacts

- [`scripts/step2_benchmark.py`](scripts/step2_benchmark.py) — reproducible
  benchmark (thread pinning, deterministic cell, MD, LBFGS, peak RSS).
- [`results/step2_benchmark.json`](results/step2_benchmark.json) — machine-readable
  record.
- [`results/step2_md_timings.csv`](results/step2_md_timings.csv) — all 100
  per-step wall times.
- [`data/step2_initial_cell.extxyz`](data/step2_initial_cell.extxyz) — initial
  108-atom cell.
- [`data/step2_after_md.extxyz`](data/step2_after_md.extxyz) — post-MD snapshot.
- [`data/step2_after_relax.extxyz`](data/step2_after_relax.extxyz) — post-LBFGS
  snapshot.

Reproduction command from the repo root:

```text
.venv_mace/Scripts/python.exe scripts/step2_benchmark.py --soft-sphere-sigma 2.70 --output results/step2_benchmark.json --tag production
```
