# Computers & Fluids submission: code map

This repository is the public code home for the methods in *Transport fidelity and domain of
validity of compact Gaussian kinetic representations for rarefied flows*.

## Shock workflow

- `dvm/src/`: archived BGK-DVM normal-shock solvers and convergence utilities.
- `train_phase_gaussian.py` and `evaluate_phase_gaussian.py`: fitted positive phase-space models.
- `train_conditional_shocks.py` and `evaluate_conditional_shocks.py`: whole-state Mach holdouts.
- `baselines/shock_matched_storage_baseline.py`: equal-storage multilinear controls.

The submitted shock arrays were produced by the historical constant-relaxation-time solver. The
separate variable-relaxation M3/JFM validation is maintained on its own review branch and is not
silently substituted for the submitted references.

## Cavity workflow

- `dvm/cavity/`: archived Shakhov-DVM source, paper inputs, build script, and smoke input.
- `train_cavity_moment_gaussian_2d.py`: the paper-aligned shared-support Gaussian map.
- `evaluate_cavity_moment_gaussian_2d.py`: full-grid evaluation and portable NPZ export.
- `baselines/cavity_svd_and_grid_baselines.py`: matched-budget bilinear and per-field SVD controls.
- `configs/cavity_*.json`: the four N=256/N=512, Kn=0.075/Kn=1 settings.

The historical Unity cavity training script was not included in the earlier result ZIP. The public
trainer is a portable source reconstruction of the archived equation, parameter count, initialization,
normalization, optimizer settings, configurations, and output contract. It should not be described as
a bitwise rerun of a missing historical checkpoint. The archived predictions and metrics remain the
evidence for the numerical values in the submitted manuscript.

## Minimal software checks

```bash
python -m unittest tests.test_cavity_data tests.test_cavity_model
bash dvm/cavity/scripts/build.sh
bash dvm/cavity/scripts/run_case.sh dvm/cavity/inputs/smoke.in
```

To regenerate a cavity Gaussian case after producing or placing the DVM moment file:

```bash
python train_cavity_moment_gaussian_2d.py --config configs/cavity_Kn0075_N512.json
python evaluate_cavity_moment_gaussian_2d.py \
  --checkpoint runs/CAVITY_moment2d_N512/model.pt \
  --data data/cavity/Kn0075/cavity_dvm_moments.dat \
  --out runs/CAVITY_moment2d_N512/eval
python baselines/cavity_svd_and_grid_baselines.py \
  --pred-npz runs/CAVITY_moment2d_N512/eval/cavity_predictions.npz \
  --N 512 --case Kn0075 --out runs/CAVITY_moment2d_N512/baselines
```

Scientific production runs require an accelerator for Gaussian training and adequate CPU memory for
the DVM. Smoke tests only verify software paths; they are not physical validation.
