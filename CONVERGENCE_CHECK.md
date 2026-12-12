# Tight-tolerance strain convergence check

**Scope:** follow-up on the saved seed-42 `data/structures/glass_p0.extxyz`. No new MD was run. This is a feasibility/effect-size check, not a replication of arXiv:2611.34156; no experimental comparison and no causal claim about that work.

## Tight zero-pressure state

`FrechetCellFilter` + LBFGS, `fmax <= 0.001 eV/Å`, max 400 steps: **52 steps**, converged = True, final fmax = 0.000990 eV/Å.

Equilibrium density **6.9537 g/cm³**; maximum residual stress **0.0041 GPa**; pressure 0.0011 GPa.

## Elastic convergence at `fmax <= 0.001 eV/Å`

| ε | B fixed | B relaxed | G fixed | G relaxed | ΔG (%) | max abs ΔE_return | max return disp | mean LBFGS steps (relax/unload) | wall (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 113.824 | 109.366 | 42.246 | 22.296 | -47.22 | 0.00002 | 0.0024 | 25.4 / 20.0 | 1354.86 |
| 0.002 | 113.827 | 109.390 | 42.247 | 21.692 | -48.65 | 0.00003 | 0.0040 | 38.2 / 36.5 | 2277.32 |
| 0.005 | 113.843 | 109.338 | 42.249 | 21.459 | -49.21 | 0.00006 | 0.0037 | 56.1 / 53.8 | 2999.97 |

Total measured tight-p0 + three-amplitude wall time: **6758.87 s** (1.877 h).

B and G are Voigt-Reuss-Hill values in GPa from symmetrized 6×6 tensors. ΔG is relative to the fixed-atom G at the same strain. The last column is the summed fixed + relaxed + unloading wall time.

## Comparison with the earlier 0.005 eV/Å sweep

| ε | G relaxed, 0.005 tol (GPa) | G relaxed, 0.001 tol (GPa) | change (GPa) |
|---:|---:|---:|---:|
| 0.002 | 25.984 | 21.692 | -4.291 |
| 0.005 | 22.224 | 21.459 | -0.765 |

The 0.002→0.005 relaxed-G gap is **0.234 GPa** at tight tolerance versus **3.760 GPa** in the earlier sweep. Tightening changes the two G values by at most **4.291 GPa**.

Across the full 0.001-to-0.005 range, tight-tolerance G varies by only **0.837 GPa** (about 3.8%).

## Interpretation

Tightening the LBFGS tolerance lowers G_relaxed(0.002) by 4.291 GPa and G_relaxed(0.005) by 0.765 GPa. The 0.002-to-0.005 gap collapses from 3.760 GPa to 0.234 GPa (about 1.1% of G). The earlier apparent strain dependence was therefore dominated by the 0.005 eV/A LBFGS stopping tolerance, not by genuine soft-spot nonlinearity at these amplitudes.

The relaxed-atom result is a local fixed-cell minimization, not a global search. The tight sweep shows that the earlier apparent strain dependence was dominated by the 0.005 eV/Å LBFGS stopping tolerance; the residual tight-tolerance variation is small. It does not identify a microscopic mechanism or make a causal claim about arXiv:2611.34156.

## Box convergence

No box hit its 300-step LBFGS cap. All relaxed and unloaded boxes met the 0.001 eV/Å target.

## Artifacts

- `data/structures/glass_p0_tight.extxyz` — tightened p0 glass.
- `results/convergence_check.json` — full tensors, per-box results, runtimes.
- `results/convergence_work/` — per-box checkpoints.
- `data/structures/convergence/` — relaxed/unloaded box structures.

**STOP.** No replica MD was run in this check.
