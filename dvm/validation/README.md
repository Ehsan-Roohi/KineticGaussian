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

The original comparison branch uses BGK with Pr=1.  The production workflow
on `agent/m3-shakhov-jfm-validation` instead uses the Shakhov operator with
`Pr=2/3`, while retaining the same hard-sphere viscosity and relaxation laws.
It therefore corrects the energy-transport defect of BGK but remains a model
collision operator rather than the Boltzmann hard-sphere integral used by DSMC.

The Shakhov collision step uses a discrete invariant projection and an exact
two-rate update: stress and other non-heat modes decay with `exp(-dt/tau)`,
whereas the heat-flux mode decays with `exp(-Pr*dt/tau)`.  Unit tests verify
mass/momentum/energy conservation, target heat flux, the Prandtl relaxation
rate, and the `Pr=1` BGK limit before the production run begins.

Production Shakhov steps also use a positivity-preserving conservative repair.
If the non-convex Shakhov update creates negative velocity-node values, the
affected spatial distribution is floored at the floating-point tiny value and
exponentially reprojected in a locally scaled basis onto its pre-collision mass,
momentum, energy, and post-collision Shakhov heat flux.  The run records the
number of affected entries and cells, the largest invariant residual before and
after repair, the four-moment residual, and the normalized heat-flux change.

## Unity submission

For the Shakhov/JFM production validation, use a dedicated checkout so the
MCWGO array in the main checkout is unaffected.  The default launcher now uses
the ordinary Unity GPU pool, requests one GPU without an A100/80-GB constraint,
and uses `x_chunk=64` so the same solver state fits standard devices:

```bash
bash scripts/unity_submit_m3_shakhov_jfm.sh
```

Slurm sends email for BEGIN, END, FAIL, and TIME_LIMIT_80.  The default address
is `roohie@umass.edu`; override it with `DVM_MAIL_USER` at submission time.
The legacy A100 profile remains available only by explicitly setting
`DVM_PRODUCTION_SLURM=slurm/m3_shakhov_jfm_a100.slurm`.

### Restartable A100 run on `gpu,gpu-preempt`

The preemptible A100 launcher saves the complete distribution, convergence
tracker, positivity counters, recentering counters, and last density profile in
an atomic NPZ checkpoint every 3000 steps.  It also requests a checkpoint when
Slurm sends `USR1` or `TERM`.  The batch job is requeued with the same job ID and
the next attempt automatically resumes that checkpoint.  If interruption occurs
after the final moments have been written, it resumes only the comparison,
validation gate, and bundle creation.

```bash
bash scripts/unity_submit_m3_shakhov_a100_preempt.sh
```

This job requests `--partition=gpu,gpu-preempt`, `--constraint=vram80`, and
`--requeue`; it rejects any allocated device whose name does not contain
`A100`.  Email notifications cover BEGIN, REQUEUE, END, FAIL, and
TIME_LIMIT_80.  Override the checkpoint interval with, for example,
`DVM_CHECKPOINT_EVERY=1500` at submission time.

After the first `[checkpoint saved]` line appears, a safe manual interruption
test is:

```bash
scancel --batch --signal=USR1 JOB_ID
```

Do not use plain `scancel JOB_ID` for this test, because that cancels the job
instead of invoking its checkpoint-and-requeue path.  Confirm the resumed log
contains `[restart loaded]` and that `Restarts` increased:

```bash
scontrol show job JOB_ID | grep -o 'Restarts=[0-9]*'
```

After a prior fullstate is available, the preferred repair-validation launcher
first replays one production step on that fullstate.  The complete M3 run starts
only when the positivity audit passes:

```bash
bash scripts/unity_submit_m3_shakhov_repair_validation.sh \
  /absolute/path/to/m3_shakhov_pr2over3_phi0p5_moments_fullstate.npz
```

If a successful repair preflight already exists in the results tree, submit
only the standard-GPU production run with:

```bash
bash scripts/unity_submit_m3_shakhov_standard_production.sh
```

This launcher locates the newest passing preflight report, refuses a failed or
missing report, and then submits `slurm/m3_shakhov_jfm_standard_gpu.slurm`.

The older BGK comparison can still be reproduced with the jobs below.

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

The Shakhov launcher writes an analogous
`m3_shakhov_pr2over3_phi0p5_validation_bundle.zip`.  It additionally contains
an explicit PASS/FAIL gate covering collision metadata, temporal convergence,
mass/momentum/energy-flux constancy, and declared fieldwise NRMSE limits
against the digitized JFM hard-sphere DSMC markers.  The bundle is written even
when the external gate fails; a failed gate makes the Slurm job fail so the
email notification cannot be mistaken for successful validation.

For a short CPU smoke test of the control flow, use a separate output root and
small step count; the result is not a physical validation:

```bash
python dvm/scripts/run_m3_hardsphere_jfm.py \
  --profile low-vram --device cpu --steps 2 \
  --output-root /tmp/kg-m3-hs-smoke
```
