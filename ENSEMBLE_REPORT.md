# Cu-Zr-Al glass replica ensemble

**Replicas in this report:** 5

**Scope:** tightened-protocol pilot ensemble of one seed-42 glass plus independent seeds 43–46 (this report includes the seeds listed above). This is not a replication of arXiv:2611.34156; there is no experimental comparison and no causal claim about that work.

All replicas use the same 2,500-step quench schedule and the tightened protocol: p0 `fmax <= 0.001 eV/Å` (seed-42 cap 400; replica cap 1000) and strained/unloaded boxes `fmax <= 0.001 eV/Å` (max 300 steps), strain 0.001/0.002/0.005, 6 CPU threads, `float64`.

## Replica provenance

| Seed | p0 density (g/cm³) | residual stress (GPa) | p0 steps | p0 fmax (eV/Å) | quench rate (K/s) |
|---:|---:|---:|---:|---:|---:|
| 42 | 6.9537 | 0.0041 | 52 | 0.000990 | 6.8e+14 |
| 43 | 6.9238 | 0.0050 | 617 | 0.001007 | 6.8e+14 |
| 44 | 6.9557 | 0.0077 | 329 | 0.000807 | 6.8e+14 |
| 45 | 6.9616 | 0.0051 | 487 | 0.000863 | 6.8e+14 |
| 46 | 6.9769 | 0.0077 | 596 | 0.000832 | 6.8e+14 |

## Per-replica moduli

### ε = 0.001

| Seed | B fix | B rel | G fix | G rel | ΔG (%) | B/G fix | B/G rel | ν fix | ν rel | max abs ΔE (meV/atom) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 113.824 | 109.366 | 42.246 | 22.296 | -47.22 | 2.694 | 4.905 | 0.335 | 0.405 | 0.00002 |
| 43 | 112.877 | 107.925 | 42.337 | 21.427 | -49.39 | 2.666 | 5.037 | 0.333 | 0.407 | 0.00003 |
| 44 | 113.474 | 109.319 | 43.097 | 23.336 | -45.85 | 2.633 | 4.684 | 0.331 | 0.400 | 0.00003 |
| 45 | 113.650 | 109.477 | 42.636 | 23.411 | -45.09 | 2.666 | 4.676 | 0.333 | 0.400 | 0.00005 |
| 46 | 114.689 | 110.872 | 43.250 | 23.790 | -44.99 | 2.652 | 4.661 | 0.333 | 0.400 | 0.00004 |

### ε = 0.002

| Seed | B fix | B rel | G fix | G rel | ΔG (%) | B/G fix | B/G rel | ν fix | ν rel | max abs ΔE (meV/atom) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 113.827 | 109.390 | 42.247 | 21.692 | -48.65 | 2.694 | 5.043 | 0.335 | 0.407 | 0.00003 |
| 43 | 112.879 | 107.769 | 42.337 | 20.730 | -51.04 | 2.666 | 5.199 | 0.333 | 0.410 | 0.00004 |
| 44 | 113.476 | 109.186 | 43.097 | 22.655 | -47.43 | 2.633 | 4.820 | 0.331 | 0.403 | 0.00004 |
| 45 | 113.653 | 109.533 | 42.636 | 22.934 | -46.21 | 2.666 | 4.776 | 0.333 | 0.402 | 0.00008 |
| 46 | 114.691 | 110.915 | 43.250 | 22.941 | -46.96 | 2.652 | 4.835 | 0.333 | 0.403 | 0.00006 |

### ε = 0.005

| Seed | B fix | B rel | G fix | G rel | ΔG (%) | B/G fix | B/G rel | ν fix | ν rel | max abs ΔE (meV/atom) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 113.843 | 109.338 | 42.249 | 21.459 | -49.21 | 2.695 | 5.095 | 0.335 | 0.408 | 0.00006 |
| 43 | 112.892 | 107.854 | 42.338 | 20.450 | -51.70 | 2.666 | 5.274 | 0.333 | 0.411 | 0.00003 |
| 44 | 113.488 | 109.142 | 43.098 | 22.412 | -48.00 | 2.633 | 4.870 | 0.331 | 0.404 | 0.00011 |
| 45 | 113.672 | 109.597 | 42.640 | 22.713 | -46.73 | 2.666 | 4.825 | 0.333 | 0.403 | 0.00002 |
| 46 | 114.707 | 110.935 | 43.252 | 22.545 | -47.88 | 2.652 | 4.921 | 0.333 | 0.405 | 0.00009 |

## Ensemble statistics (n = 5)

| Quantity | Mean | SD | SEM | Min | Max |
|---|---:|---:|---:|---:|---:|
| p0 density (g/cm³) | 6.9544 | 0.0194 | 0.0087 | 6.9238 | 6.9769 |
| p0 residual stress (GPa) | 0.0059 | 0.0017 | 0.0007 | 0.0041 | 0.0077 |

### ε = 0.001

| Quantity | Mean | SD | SEM |
|---|---:|---:|---:|
| B fixed (GPa) | 113.703 | 0.657 | 0.294 |
| B relaxed (GPa) | 109.392 | 1.044 | 0.467 |
| G fixed (GPa) | 42.713 | 0.447 | 0.200 |
| G relaxed (GPa) | 22.852 | 0.970 | 0.434 |
| ΔG (%) | -46.51 | 1.84 | 0.82 |
| B/G fixed | 2.662 | 0.022 | 0.010 |
| B/G relaxed | 4.793 | 0.170 | 0.076 |
| ν fixed | 0.333 | 0.001 | 0.001 |
| ν relaxed | 0.402 | 0.003 | 0.001 |
| mean max |ΔE| (meV/atom) | 0.00004 | 0.00001 | 0.00001 |

### ε = 0.002

| Quantity | Mean | SD | SEM |
|---|---:|---:|---:|
| B fixed (GPa) | 113.705 | 0.657 | 0.294 |
| B relaxed (GPa) | 109.359 | 1.119 | 0.501 |
| G fixed (GPa) | 42.713 | 0.447 | 0.200 |
| G relaxed (GPa) | 22.190 | 0.964 | 0.431 |
| ΔG (%) | -48.06 | 1.89 | 0.84 |
| B/G fixed | 2.662 | 0.022 | 0.010 |
| B/G relaxed | 4.934 | 0.180 | 0.081 |
| ν fixed | 0.333 | 0.001 | 0.001 |
| ν relaxed | 0.405 | 0.003 | 0.001 |
| mean max |ΔE| (meV/atom) | 0.00005 | 0.00002 | 0.00001 |

### ε = 0.005

| Quantity | Mean | SD | SEM |
|---|---:|---:|---:|
| B fixed (GPa) | 113.720 | 0.658 | 0.294 |
| B relaxed (GPa) | 109.373 | 1.101 | 0.493 |
| G fixed (GPa) | 42.715 | 0.447 | 0.200 |
| G relaxed (GPa) | 21.916 | 0.953 | 0.426 |
| ΔG (%) | -48.70 | 1.89 | 0.85 |
| B/G fixed | 2.662 | 0.022 | 0.010 |
| B/G relaxed | 4.997 | 0.186 | 0.083 |
| ν fixed | 0.333 | 0.001 | 0.001 |
| ν relaxed | 0.406 | 0.003 | 0.001 |
| mean max |ΔE| (meV/atom) | 0.00006 | 0.00004 | 0.00002 |

## STZ / unloading flag

No replica exceeded the `|ΔE_return| > 0.5 meV/atom` flag at any strain.

The per-replica column is each replica's maximum unloading error; the statistics row labeled `mean max |ΔE|` is the mean of those per-replica maxima. The global maximum is **0.000109 meV/atom** (seed 44, ε = 0.005).

The 5-replica mean G_relaxed gap from ε=0.002 to ε=0.005 is **0.2746 GPa**; the direct seed-42 0.001-vs-0.005 comparison is 0.234 GPa.

## Notes

- Seed 42 is the tightened `results/convergence_check.json`; seeds 43–46 are `results/seed_<S>_elastic.json`.
- Replica p0 used a 1000-step cap. Seed 43 required 617 steps; its initial 400-step attempt hit 0.234 GPa and was discarded. The fmax target remained 0.001 eV/Å.
- All values are single 108-atom glasses with one quench history each; the SD/SEM reflect replica-to-replica variation, not experimental uncertainty.
- The relaxed moduli are local fixed-cell LBFGS minima at the stated strain amplitudes; they are not a global search or a finite-temperature elastic constant.
- No experimental comparison and no causal claim about arXiv:2611.34156.

**STOP.**
