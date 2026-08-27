# Paper cavity Shakhov-DVM reference

This directory contains the archived reduced-distribution Fortran solver that generated the
lid-driven-cavity reference family used by the Gaussian-representation study. It solves a
Shakhov model equation with fully diffuse isothermal walls; it is not a full Boltzmann solver.

The paper-aligned inputs are `inputs/kn0075_paper.in` and `inputs/kn1_paper.in`. Both use a
65 by 65 physical grid, 41 velocity nodes per Cartesian direction on [-5,5], lid speed 0.1,
wall temperature 1, Prandtl number 2/3, and a residual tolerance of 1e-7.

```bash
bash dvm/cavity/scripts/build.sh
bash dvm/cavity/scripts/run_case.sh dvm/cavity/inputs/smoke.in
OMP_NUM_THREADS=16 bash dvm/cavity/scripts/run_case.sh dvm/cavity/inputs/kn0075_paper.in
OMP_NUM_THREADS=16 bash dvm/cavity/scripts/run_case.sh dvm/cavity/inputs/kn1_paper.in
```

The code writes Tecplot BLOCK field files, the complete 20-channel moment file, selected VDF
samples, a residual history, and JSON convergence metadata. A completed run must report
`"converged": true` before its fields are used as a reference.
