# DVM reference solvers

This directory contains both the current JCP certification workflow and older
Unity launch scripts retained for provenance.

## Current workflow

- `configs/jcp_high_mach_cases.json`: campaign matrix;
- `src/dvm_velocity_grid.py`: composite velocity quadrature;
- `src/dvm_bgk_normal_shock_conservative_hmom_densemicro.py`: production solver;
- `scripts/audit_velocity_grid.py`: equilibrium quadrature audit;
- `scripts/prepare_jcp_dvm_suite.py`: generated task manifests;
- `scripts/check_jcp_grid_convergence.py`: spatial/velocity convergence gate;
- `scripts/unity_submit_jcp_dvm.sh`: supported Unity entry point;
- `scripts/unity_status_jcp_dvm.sh`: dependency-chain status.

Submit the current campaign from the repository root:

```bash
bash dvm/scripts/unity_submit_jcp_dvm.sh /project/pi_roohie_umass_edu/BGK_shock
```

## Legacy launchers

Files named `scripts/submit_dvm_M*_*.sh` preserve earlier uniform-grid and
pre-maintenance runs. They are useful for provenance and diagnosis, but their
outputs must not be treated as JCP-certified references. They remain in place
for now so existing Unity job records and commands are not broken.

The release gate and known limitations are documented in
`../docs/REPRODUCIBILITY.md` and `../docs/RELEASE_CHECKLIST.md`.

## Mach-3 external hard-sphere comparison

The dedicated workflow in [`validation/README.md`](validation/README.md)
uses local `tau=mu/p` with the hard-sphere exponent `phi=0.5`, then generates
the Jadhav et al. JFM comparison figure and quantitative tables automatically.
Separate Slurm entry points are provided for 80-GB and 48-GB GPUs.  This path
does not alter the default constant-tau behavior used by historical runs.

The Shakhov extension on `agent/m3-shakhov-jfm-validation` preserves
`mu/mu1=(T/T1)^0.5` and `tau/tau1=(T/T1)^0.5*(p1/p)`, sets `Pr=2/3`, and adds
conservative heat-mode projection, exact two-rate collision relaxation, an
A100-only Unity launcher, and automatic external-validation gates.
