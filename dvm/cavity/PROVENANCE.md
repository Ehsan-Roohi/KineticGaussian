# Source provenance

`src/dvm2d_cavity_shakhov.f90` is copied without numerical changes from the archived
`dvm2d_cavity_code.zip` package created on 2026-07-04. Its SHA-256 checksum is:

```text
084e11a04cf512fd78923d3e78c9e757d4b2015f08ee4af2e7e0ca327459b5e7
```

The Kn=1 paper input is checked against the archived converged run metadata
(`65 x 65`, `nv=41`, final residual `9.5634823659200667e-8`). The Kn=0.075 input uses the
same paper grid and velocity resolution recorded in the submitted manuscript. The portable
build/run wrappers were added for this public repository and do not alter the Fortran solver.
