# Cu-Zr-Al glass replica ensemble

**Replicas in this report:** 3

**Scope:** tightened-protocol pilot ensemble of one seed-42 glass plus independent seeds 43–46 (this report includes the seeds listed above). This is not a replication of arXiv:2611.34156; there is no experimental comparison and no causal claim about that work.

All replicas use the same 2,500-step quench schedule and the tightened protocol: p0 `fmax <= 0.001 eV/Å` (seed-42 cap 400; replica cap 1000) and strained/unloaded boxes `fmax <= 0.001 eV/Å` (max 300 steps), strain 0.001/0.002/0.005, 6 CPU threads, `float64`.

## Replica provenance

| Seed | p0 density (g/cm³) | residual stress (GPa) | p0 steps | p0 fmax (eV/Å) | quench rate (K/s) |
|---:|---:|---:|---:|---:|---:|
| 42 | 6.9537 | 0.0041 | 52 | 0.000990 | 6.8e+14 |
| 43 | 6.9238 | 0.0050 | 617 | 0.001007 | 6.8e+14 |
| 44 | 6.9557 | 0.0077 | 329 | 0.000807 | 6.8e+14 |

## Per-replica moduli

### ε = 0.001

| Seed | B fix | B rel | G fix | G rel | ΔG (%) | B/G fix | B/G rel | ν fix | ν rel | max abs ΔE (meV/atom) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 113.824 | 109.366 | 42.246 | 22.296 | -47.22 | 2.694 | 4.905 | 0.335 | 0.405 | 0.00002 |
| 43 | 112.877 | 107.925 | 42.337 | 21.427 | -49.39 | 2.666 | 5.037 | 0.333 | 0.407 | 0.00003 |
| 44 | 113.474 | 109.319 | 43.097 | 23.336 | -45.85 | 2.633 | 4.684 | 0.331 | 0.400 | 0.00003 |

### ε = 0.002

| Seed | B fix | B rel | G fix | G rel | ΔG (%) | B/G fix | B/G rel | ν fix | ν rel | max abs ΔE (meV/atom) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 113.827 | 109.390 | 42.247 | 21.692 | -48.65 | 2.694 | 5.043 | 0.335 | 0.407 | 0.00003 |
| 43 | 112.879 | 107.769 | 42.337 | 20.730 | -51.04 | 2.666 | 5.199 | 0.333 | 0.410 | 0.00004 |
| 44 | 113.476 | 109.186 | 43.097 | 22.655 | -47.43 | 2.633 | 4.820 | 0.331 | 0.403 | 0.00004 |

### ε = 0.005

| Seed | B fix | B rel | G fix | G rel | ΔG (%) | B/G fix | B/G rel | ν fix | ν rel | max abs ΔE (meV/atom) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 113.843 | 109.338 | 42.249 | 21.459 | -49.21 | 2.695 | 5.095 | 0.335 | 0.408 | 0.00006 |
| 43 | 112.892 | 107.854 | 42.338 | 20.450 | -51.70 | 2.666 | 5.274 | 0.333 | 0.411 | 0.00003 |
| 44 | 113.488 | 109.142 | 43.098 | 22.412 | -48.00 | 2.633 | 4.870 | 0.331 | 0.404 | 0.00011 |

## Ensemble statistics (n = 3)

| Quantity | Mean | SD | SEM | Min | Max |
|---|---:|---:|---:|---:|---:|
| p0 density (g/cm³) | 6.9444 | 0.0179 | 0.0103 | 6.9238 | 6.9557 |
| p0 residual stress (GPa) | 0.0056 | 0.0019 | 0.0011 | 0.0041 | 0.0077 |

### ε = 0.001

| Quantity | Mean | SD | SEM |
|---|---:|---:|---:|
| B fixed (GPa) | 113.392 | 0.479 | 0.276 |
| B relaxed (GPa) | 108.870 | 0.819 | 0.473 |
| G fixed (GPa) | 42.560 | 0.467 | 0.270 |
| G relaxed (GPa) | 22.353 | 0.956 | 0.552 |
| ΔG (%) | -47.49 | 1.78 | 1.03 |
| B/G fixed | 2.664 | 0.031 | 0.018 |
| B/G relaxed | 4.875 | 0.178 | 0.103 |
| ν fixed | 0.333 | 0.002 | 0.001 |
| ν relaxed | 0.404 | 0.003 | 0.002 |
| max abs ΔE (meV/atom) | 0.00003 | 0.00001 | 0.00001 |

### ε = 0.002

| Quantity | Mean | SD | SEM |
|---|---:|---:|---:|
| B fixed (GPa) | 113.394 | 0.479 | 0.277 |
| B relaxed (GPa) | 108.782 | 0.883 | 0.510 |
| G fixed (GPa) | 42.560 | 0.467 | 0.270 |
| G relaxed (GPa) | 21.692 | 0.963 | 0.556 |
| ΔG (%) | -49.04 | 1.83 | 1.06 |
| B/G fixed | 2.665 | 0.031 | 0.018 |
| B/G relaxed | 5.020 | 0.191 | 0.110 |
| ν fixed | 0.333 | 0.002 | 0.001 |
| ν relaxed | 0.407 | 0.003 | 0.002 |
| max abs ΔE (meV/atom) | 0.00003 | 0.00001 | 0.00000 |

### ε = 0.005

| Quantity | Mean | SD | SEM |
|---|---:|---:|---:|
| B fixed (GPa) | 113.408 | 0.481 | 0.278 |
| B relaxed (GPa) | 108.778 | 0.807 | 0.466 |
| G fixed (GPa) | 42.562 | 0.466 | 0.269 |
| G relaxed (GPa) | 21.440 | 0.981 | 0.566 |
| ΔG (%) | -49.64 | 1.89 | 1.09 |
| B/G fixed | 2.665 | 0.031 | 0.018 |
| B/G relaxed | 5.080 | 0.202 | 0.117 |
| ν fixed | 0.333 | 0.002 | 0.001 |
| ν relaxed | 0.408 | 0.003 | 0.002 |
| max abs ΔE (meV/atom) | 0.00007 | 0.00004 | 0.00002 |

## STZ / unloading flag

No replica exceeded the `|ΔE_return| > 0.5 meV/atom` flag at any strain.

## Notes

- Seed 42 is the tightened `results/convergence_check.json`; seeds 43–46 are `results/seed_<S>_elastic.json`.
- Replica p0 used a 1000-step cap. Seed 43 required 617 steps; its initial 400-step attempt hit 0.234 GPa and was discarded. The fmax target remained 0.001 eV/Å.
- All values are single 108-atom glasses with one quench history each; the SD/SEM reflect replica-to-replica variation, not experimental uncertainty.
- The relaxed moduli are local fixed-cell LBFGS minima at the stated strain amplitudes; they are not a global search or a finite-temperature elastic constant.
- No experimental comparison and no causal claim about arXiv:2611.34156.

**STOP.**
