# Cu–Zr–Al metallic glass shear stiffness under strain relaxation

Five-replica feasibility pilot of the elastic response of a 108-atom
Cu46.3Zr46.3Al7.4 metallic glass using the zero-shot
`mace-omat-0-medium` machine-learned potential on CPU (`float64`, 6 threads).

![Fixed-atom vs relaxed-atom B and G across five replicas and three strains](figures/01_ensemble_moduli.png)

## Headline

Across five independent quench histories, the fixed-atom (affine) shear
modulus is **42.71 ± 0.45 GPa** (mean ± SD), while relaxing atomic positions at
fixed cell lowers it to **22.85 ± 0.97 GPa** at ε = 0.001, **22.19 ± 0.96 GPa**
at ε = 0.002, and **21.92 ± 0.95 GPa** at ε = 0.005. The bulk modulus is much
less affected: **113.70 ± 0.66 GPa fixed → 109.39 ± 1.04 GPa relaxed** at
ε = 0.001.

The earlier apparent 0.002→0.005 softening was largely a
**LBFGS stopping-tolerance artifact**: tightening `fmax` from 0.005 to
0.001 eV/Å collapsed the seed-42 0.002→0.005 relaxed-G gap from **3.760 GPa to
0.234 GPa** (the 5-replica mean gap is 0.275 GPa). The final ensemble
therefore uses the tightened `fmax = 0.001 eV/Å` protocol throughout.

## Five-replica headline table

Mean ± SD over seeds 42–46. `ΔG` is relative to the fixed-atom G at the same
strain. `SEM = SD/√5`; full per-replica and SEM tables are in
[`ENSEMBLE_REPORT.md`](ENSEMBLE_REPORT.md).

| ε | B fixed (GPa) | B relaxed (GPa) | G fixed (GPa) | G relaxed (GPa) | ΔG (%) | B/G relaxed | ν relaxed | mean max \|ΔE\| (meV/atom) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 113.703 ± 0.657 | 109.392 ± 1.044 | 42.713 ± 0.447 | 22.852 ± 0.970 | −46.51 ± 1.84 | 4.793 ± 0.170 | 0.402 ± 0.003 | 0.00004 |
| 0.002 | 113.705 ± 0.657 | 109.359 ± 1.119 | 42.713 ± 0.447 | 22.190 ± 0.964 | −48.06 ± 1.89 | 4.934 ± 0.180 | 0.405 ± 0.003 | 0.00005 |
| 0.005 | 113.720 ± 0.658 | 109.373 ± 1.101 | 42.715 ± 0.447 | 21.916 ± 0.953 | −48.70 ± 1.89 | 4.997 ± 0.186 | 0.406 ± 0.003 | 0.00006 |

Equilibrium density: **6.9544 ± 0.0194 g/cm³**; maximum residual stress:
**0.0059 ± 0.0017 GPa**. No replica exceeded the STZ/unloading flag
`|ΔE_return| > 0.5 meV/atom`. The tabulated unloading column is the 5-replica
mean of each replica’s maximum; the global maximum across all 360 boxes is
**0.000109 meV/atom** (seed 44, ε = 0.005).

## Protocol

- **Five independent 108-atom glasses**, seeds 42–46, composition
  Cu46.3Zr46.3Al7.4 (50 Cu, 50 Zr, 8 Al), initial density 7.0 g/cm³.
- **Quench:** 750 steps at 2000 K → 1,250-step linear ramp to 300 K → 500 steps
  at 300 K. Langevin NVT, `dt = 2 fs`, total 5.0 ps, friction
  `0.01 fs⁻¹`, nominal rate **6.8 × 10¹⁴ K/s**. This is a fast pilot quench,
  not a laboratory cooling rate.
- **p0 relaxation:** `FrechetCellFilter` + LBFGS, `fmax <= 0.001 eV/Å`.
  Seed 42 used a 400-step cap and converged in 52 steps. Replicas used a
  1000-step cap (seed 43 needed 617 steps; an initial 400-step attempt at
  0.234 GPa was discarded). Final residual stresses are 0.004–0.008 GPa.
- **Elastic tensor:** central finite differences at ε = 0.001, 0.002, 0.005
  over all six Voigt modes (±ε, 12 boxes per amplitude). Fixed-atom boxes are
  affine; relaxed-atom boxes use cell-fixed LBFGS (`fmax <= 0.001 eV/Å`,
  max 300 steps). B and G are Voigt-Reuss-Hill averages of the symmetrized
  6×6 tensor.
- **Unloading:** every relaxed box is mapped back to the p0 cell by fractional
  coordinates, re-relaxed, and compared with the starting p0 glass.

### Tight-tolerance finding

On the saved seed-42 glass:

| Protocol | G relaxed at ε=0.002 | G relaxed at ε=0.005 | 0.002→0.005 gap |
|---|---:|---:|---:|
| original `fmax = 0.005 eV/Å` | 25.984 GPa | 22.224 GPa | **3.760 GPa** |
| tightened `fmax = 0.001 eV/Å` | 21.692 GPa | 21.459 GPa | **0.234 GPa** |

Tightening the stopping tolerance lowered `G_relaxed(0.002)` by 4.291 GPa and
`G_relaxed(0.005)` by 0.765 GPa. The earlier strain dependence was therefore
dominated by the looser LBFGS stopping tolerance, not by genuine soft-spot
nonlinearity at these amplitudes. See
[`CONVERGENCE_CHECK.md`](CONVERGENCE_CHECK.md).

## Reproduce

The environment is Python 3.11.18; pinned direct and transitive versions are
in [`requirements.txt`](requirements.txt).

```text
python -m venv .venv_mace
.venv_mace/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv_mace/Scripts/python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv_mace/Scripts/python.exe scripts/run_replicas.py --seeds 43 44 45 46
.venv_mace/Scripts/python.exe scripts/summarize_ensemble.py
.venv_mace/Scripts/python.exe scripts/plot_ensemble.py
```

`scripts/run_replicas.py --plan` prints which stages are pending and never
loads the model. Seed 42 is the tightened
[`results/convergence_check.json`](results/convergence_check.json);
`scripts/convergence_check.py` reproduces it from the saved p0 glass. All
checkpoints are resumable, and the script skips seeds whose
`results/seed_<S>_elastic.json` is complete.

Structure checkpoints (`*.extxyz`) are intentionally gitignored. A fresh clone
can run `summarize_ensemble.py` from the committed JSON, but rerunning
`convergence_check.py` requires regenerating `data/structures/glass_p0.extxyz`
through the seed-42 pipeline (`step2_benchmark.py` → `step3_quench.py` →
`step4_elastic.py --stage p0`).

## Repository map

| Path | Purpose |
|---|---|
| [`ENSEMBLE_REPORT.md`](ENSEMBLE_REPORT.md) | Per-replica and 5-replica statistics, STZ flags |
| [`results/ensemble_5replicas.json`](results/ensemble_5replicas.json) | Machine-readable ensemble and per-replica data |
| [`CONVERGENCE_CHECK.md`](CONVERGENCE_CHECK.md) | Tight-tolerance convergence study |
| [`BATCH1_CHECK.md`](BATCH1_CHECK.md) | Interim three-replica consistency check |
| [`PILOT_REPORT.md`](PILOT_REPORT.md) | Original single-glass pilot report |
| [`STEP2_BENCHMARK.md`](STEP2_BENCHMARK.md) | CPU timing and memory benchmark |
| [`requirements.txt`](requirements.txt) | Full pinned Python environment |
| [`requirements-step2.txt`](requirements-step2.txt) | Step-2-only pinned environment |
| [`LICENSE`](LICENSE) | MIT license |
| [`scripts/`](scripts/) | Quench, elastic, convergence, replica, aggregation, plotting |
| [`figures/01_ensemble_moduli.png`](figures/01_ensemble_moduli.png) | 300-DPI summary figure |

## Scope limits

- One 108-atom cell per seed, one fast quench per seed; the SD/SEM describe
  replica-to-replica scatter, not experimental uncertainty.
- Zero-shot `mace-omat-0-medium`; no training, fine-tuning, or experimental
  comparison is performed.
- Relaxed moduli are local fixed-cell LBFGS minima at finite strain; they are
  not infinitesimal or finite-temperature elastic constants, and they are not
  a global search.
- This is a feasibility/effect-size pilot, not a replication of
  arXiv:2611.34156, and it makes no causal claim about that work.

## License

MIT. See [`LICENSE`](LICENSE).
