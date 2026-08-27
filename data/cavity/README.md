# Cavity data placement

The large paper inputs are not duplicated in Git. Place the corresponding Tecplot BLOCK files
under this directory, or point a configuration's `data_path` to their location.

Expected files for the supplied configurations:

- `Kn0075/cavity_dvm_moments.dat`
- `Kn1/cavity_dvm_moments.dat`

They can be regenerated with `dvm/cavity/scripts/run_case.sh`. The loader also accepts an NPZ
containing `x`, `y`, `dvm` (or `values`), and `keys`.
