# Mach-3 hard-sphere-viscosity comparison

This workflow reruns the existing Mach-3 BGK-DVM normal shock with the local
relaxation time

```text
mu/mu1 = (T/T1)^0.5
tau/tau1 = (T/T1)^0.5 * (p1/p)
```

and compares the converged moment profiles with the hard-sphere DSMC markers
digitized from Fig. 6 of:

R. S. Jadhav, A. Gavasane, and A. Agrawal, *J. Fluid Mech.* **929**, A37
(2021), <https://doi.org/10.1017/jfm.2021.858>.

The vector markers were extracted from the publisher PDF.  The comparison uses
the paper's Eq. (3.17),

```text
x/lambda0 = (5/4)*sqrt(pi/8)*x_tilde,
```

and translates the present profiles so the velocity midpoint is at the origin.
No horizontal scale is fitted.

The present collision operator remains BGK with Pr=1.  Setting the hard-sphere
viscosity exponent does not make it a Boltzmann or DSMC collision operator;
the generated figure is therefore a transparent cross-model comparison.

## Unity submission

From the repository root, update the validation branch and choose exactly one
of the following jobs.  Both use the same physical and numerical resolution;
only the spatial chunk size differs.

High-VRAM (80 GB, `x_chunk=256`):

```bash
mkdir -p logs
sbatch --output=logs/%x_%j.out --error=logs/%x_%j.err slurm/m3_hardsphere_jfm_high_vram.slurm
```

Lower-VRAM (48 GB, `x_chunk=32`):

```bash
mkdir -p logs
sbatch --output=logs/%x_%j.out --error=logs/%x_%j.err slurm/m3_hardsphere_jfm_low_vram.slurm
```

Override the defaults when needed:

```bash
export KGFR_REPO_ROOT=/project/pi_roohie_umass_edu/github_sync/KineticGaussian
export DVM_PYTHON=/work/pi_roohie_umass_edu/roohie_umass_edu/.conda/envs/dsmc-gpu/bin/python
export KGFR_RESULTS_ROOT=/project/pi_roohie_umass_edu/KineticGaussian_results
```

## Automatic products

The selected profile writes under
`$KGFR_RESULTS_ROOT/m3_hardsphere_phi0p5/<profile>/`:

- final moments and full velocity-distribution state (`.npz`);
- native DVM profile image;
- `jfm_comparison/m3_jadhav_jfm2021_comparison.pdf` and `.png`;
- fieldwise NRMSE and maximum absolute errors (`.csv`);
- machine-readable provenance and interpretation guard (`.json`);
- SHA-256 checksums.
- a compact `m3_hardsphere_phi0p5_validation_bundle.zip` containing the
  moments, figures, metrics, and provenance but excluding the large full-state
  array, ready to upload for review.

For a short CPU smoke test of the control flow, use a separate output root and
small step count; the result is not a physical validation:

```bash
python dvm/scripts/run_m3_hardsphere_jfm.py \
  --profile low-vram --device cpu --steps 2 \
  --output-root /tmp/kg-m3-hs-smoke
```
