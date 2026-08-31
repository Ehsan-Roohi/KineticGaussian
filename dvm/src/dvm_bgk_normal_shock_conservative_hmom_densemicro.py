#!/usr/bin/env python
import argparse
import json
import os
import signal
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dvm_bgk_normal_shock_conservative import (
    normal_shock_states,
    make_vgrid,
    state_maxwellian,
    moments,
    moments_chunked,
    conservative_discrete_maxwellian,
    conservative_discrete_maxwellian_chunked,
    advance_bgk_chunked,
    advance_shakhov_chunked,
    find_crossing,
    recenter_f,
)
from dvm_velocity_grid import (
    CompositeGridSpec,
    composite_velocity_quadrature,
    grid_metadata,
)
from dvm_temporal_convergence import TemporalConvergenceTracker


RESTART_VERSION = 1
CHECKPOINT_EXIT_CODE = 75
_checkpoint_requested = False
_checkpoint_signal = None


def request_checkpoint(signum, _frame):
    """Ask the time-stepping loop to checkpoint at the next safe boundary."""

    global _checkpoint_requested, _checkpoint_signal
    _checkpoint_requested = True
    _checkpoint_signal = signal.Signals(signum).name
    print(
        f"[checkpoint] received {_checkpoint_signal}; saving at next step boundary",
        flush=True,
    )


def higher_moments(
    f, v, v2, w, rho, ux, T, qx, sig, chunk=64, prandtl=1.0
):
    """
    Higher-order diagnostics.

    Important:
    mxxx_neq and Rxx_neq are computed from f - Md, where Md is the local
    conservative discrete Maxwellian. This removes equilibrium/quadrature
    offsets and gives quantities that vanish in the upstream/downstream
    Maxwellian plateaus.

    Rxx_closure additionally subtracts the leading Grad-13 stress contribution.
    We keep both Rxx_neq and Rxx_closure for diagnostics.
    """
    nx = f.shape[0]
    device = f.device
    dtype = f.dtype

    keys = [
        "M300_neq", "M120_neq", "M102_neq",
        "M400_raw", "M400_neq", "M400_eq_discrete", "M400_continuum_excess",
        "M220_raw", "M202_raw", "M040_raw",
        "qx_neq_discrete", "sig_neq_discrete",
        "mxxx", "Rxx_neq", "Rxx_closure",
        "skewx_neq", "kurtx_raw",
        "Qxx_bgk", "Qx_bgk", "Qxx_collision", "Qx_collision",
        "mxxx_norm", "Rxx_neq_norm", "Rxx_closure_norm",
        "Qxx_norm", "Qx_norm",
    ]

    out = {k: torch.zeros(nx, device=device, dtype=dtype) for k in keys}
    eps = torch.tensor(1.0e-30, device=device, dtype=dtype)

    for i0 in range(0, nx, chunk):
        i1 = min(nx, i0 + chunk)

        Fi = f[i0:i1, :]
        rhoi = rho[i0:i1]
        uxi = ux[i0:i1]
        Ti = T[i0:i1]

        # Local conservative discrete Maxwellian for exact equilibrium subtraction.
        Md = conservative_discrete_maxwellian(v, v2, w, rhoi, uxi, Ti, niter=4)
        Gi = Fi - Md

        Cx = v[None, :, 0] - uxi[:, None]
        Cy = v[None, :, 1]
        Cz = v[None, :, 2]
        C2 = Cx**2 + Cy**2 + Cz**2
        ww = w[None, :]

        # Nonequilibrium/excess odd and mixed moments
        M300_neq = torch.sum(Gi * ww * Cx**3, dim=1)
        M120_neq = torch.sum(Gi * ww * Cx * Cy**2, dim=1)
        M102_neq = torch.sum(Gi * ww * Cx * Cz**2, dim=1)
        qx_neq_discrete = 0.5 * torch.sum(Gi * ww * C2 * Cx, dim=1)
        sig_neq_discrete = torch.sum(Gi * ww * (Cx**2 - C2 / 3.0), dim=1)

        # Raw even moments kept only for diagnostics/kurtosis.
        M400_raw = torch.sum(Fi * ww * Cx**4, dim=1)
        M400_eq_discrete = torch.sum(Md * ww * Cx**4, dim=1)
        M400_neq = torch.sum(Gi * ww * Cx**4, dim=1)
        M400_continuum_excess = M400_raw - 3.0 * rhoi * Ti**2
        M220_raw = torch.sum(Fi * ww * Cx**2 * Cy**2, dim=1)
        M202_raw = torch.sum(Fi * ww * Cx**2 * Cz**2, dim=1)
        M040_raw = torch.sum(Fi * ww * Cy**4, dim=1)

        # R13-style higher-order moment diagnostics.
        mxxx = torch.sum(Gi * ww * (Cx**3 - (3.0/5.0)*Cx*C2), dim=1)
        Rxx_neq = torch.sum(Gi * ww * C2 * (Cx**2 - C2/3.0), dim=1)

        # Optional closure residual after removing leading Grad-13 stress contribution.
        # This is diagnostic only; for paper use both Rxx_neq and Rxx_closure.
        Rxx_closure = Rxx_neq - 7.0 * Ti * sig_neq_discrete

        # Legacy BGK production keys are retained for backward compatibility;
        # the collision-generic keys include the selected Prandtl number.
        Qxx_bgk = -sig_neq_discrete
        Qx_bgk = -2.0 * qx_neq_discrete
        Qxx_collision = -sig_neq_discrete
        Qx_collision = -2.0 * prandtl * qx_neq_discrete

        skewx_neq = M300_neq / torch.clamp(rhoi * Ti**1.5, min=eps)
        kurtx_raw = M400_raw / torch.clamp(rhoi * Ti**2, min=eps)

        mxxx_norm = mxxx / torch.clamp(rhoi * Ti**1.5, min=eps)
        Rxx_neq_norm = Rxx_neq / torch.clamp(rhoi * Ti**2, min=eps)
        Rxx_closure_norm = Rxx_closure / torch.clamp(rhoi * Ti**2, min=eps)
        Qxx_norm = Qxx_bgk / torch.clamp(rhoi * Ti, min=eps)
        Qx_norm = Qx_collision / torch.clamp(rhoi * Ti**1.5, min=eps)

        sl = slice(i0, i1)
        out["M300_neq"][sl] = M300_neq
        out["M120_neq"][sl] = M120_neq
        out["M102_neq"][sl] = M102_neq
        out["qx_neq_discrete"][sl] = qx_neq_discrete
        out["sig_neq_discrete"][sl] = sig_neq_discrete
        out["M400_raw"][sl] = M400_raw
        out["M400_eq_discrete"][sl] = M400_eq_discrete
        out["M400_neq"][sl] = M400_neq
        out["M400_continuum_excess"][sl] = M400_continuum_excess
        out["M220_raw"][sl] = M220_raw
        out["M202_raw"][sl] = M202_raw
        out["M040_raw"][sl] = M040_raw
        out["mxxx"][sl] = mxxx
        out["Rxx_neq"][sl] = Rxx_neq
        out["Rxx_closure"][sl] = Rxx_closure
        out["skewx_neq"][sl] = skewx_neq
        out["kurtx_raw"][sl] = kurtx_raw
        out["Qxx_bgk"][sl] = Qxx_bgk
        out["Qx_bgk"][sl] = Qx_bgk
        out["Qxx_collision"][sl] = Qxx_collision
        out["Qx_collision"][sl] = Qx_collision
        out["mxxx_norm"][sl] = mxxx_norm
        out["Rxx_neq_norm"][sl] = Rxx_neq_norm
        out["Rxx_closure_norm"][sl] = Rxx_closure_norm
        out["Qxx_norm"][sl] = Qxx_norm
        out["Qx_norm"][sl] = Qx_norm

    return out


def save_npz(
    path, x_scaled, x_mfp, rho, ux, T, qx, sig, states, xhalf_mfp, extra,
    metadata=None,
):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    qx_corrected = extra.get("qx_neq_discrete", qx)
    sig_corrected = extra.get("sig_neq_discrete", sig)

    data = {
        "x": x_scaled,
        "x_tilde": x_mfp,
        "x_mfp": x_mfp,
        "rho": rho.detach().cpu().numpy(),
        "ux": ux.detach().cpu().numpy(),
        "T": T.detach().cpu().numpy(),
        "qx": qx_corrected.detach().cpu().numpy(),
        "qx_raw": qx.detach().cpu().numpy(),
        "sigma_xx": sig_corrected.detach().cpu().numpy(),
        "sig": sig_corrected.detach().cpu().numpy(),
        "sig_raw": sig.detach().cpu().numpy(),
        "states": np.array([
            states["rho1"], states["u1"], states["T1"],
            states["rho2"], states["u2"], states["T2"]
        ]),
        "xhalf_mfp": np.array(xhalf_mfp),
        "kn_eff": np.array(1.0/(2.0*xhalf_mfp)),
    }

    for k, val in extra.items():
        data[k] = val.detach().cpu().numpy()

    if metadata:
        data.update(metadata)

    np.savez(path, **data)
    print(f"[saved] {path}", flush=True)


def plot_basic(path, out):
    z = np.load(path)
    x = z["x"]
    collision_model = (
        str(np.asarray(z["collision_model"]).reshape(()).item())
        if "collision_model" in z
        else "BGK"
    )
    fig, axes = plt.subplots(5, 1, figsize=(9, 10.5), sharex=True)
    for ax, key, lab in zip(
        axes,
        ["rho", "ux", "T", "qx", "sigma_xx"],
        [r"$\rho$", r"$u_x$", r"$T$", r"$q_x$", r"$\sigma_{xx}$"]
    ):
        ax.plot(x, z[key], lw=2)
        ax.set_ylabel(lab)
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel(r"scaled coordinate $x/(2L_\lambda)$")
    fig.suptitle(
        f"Conservative DVM {collision_model} normal shock with higher-moment diagnostics"
    )
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(f"[plot] {out}", flush=True)


def new_shakhov_positivity_diagnostics(device, dtype):
    """Create accelerator-resident cumulative diagnostics for Shakhov repair."""
    return {
        "candidate_entry_count": 0,
        "collision_cell_count": 0,
        "negative_entry_count": torch.zeros((), device=device, dtype=torch.int64),
        "floor_repair_entry_count": torch.zeros(
            (), device=device, dtype=torch.int64
        ),
        "repaired_cell_count": torch.zeros((), device=device, dtype=torch.int64),
        "minimum_unrepaired_value": torch.full(
            (), float("inf"), device=device, dtype=dtype
        ),
        "maximum_pre_repair_invariant_relative_error": torch.zeros(
            (), device=device, dtype=dtype
        ),
        "maximum_post_repair_invariant_relative_error": torch.zeros(
            (), device=device, dtype=dtype
        ),
        "maximum_repair_heat_flux_relative_change": torch.zeros(
            (), device=device, dtype=dtype
        ),
        "maximum_post_repair_four_moment_relative_error": torch.zeros(
            (), device=device, dtype=dtype
        ),
    }


def shakhov_positivity_metadata(diagnostics):
    """Convert cumulative accelerator diagnostics into NPZ-safe scalars."""
    if diagnostics is None:
        return {}

    def value(key):
        item = diagnostics[key]
        if isinstance(item, torch.Tensor):
            return item.detach().cpu().item()
        return item

    candidate_entries = int(value("candidate_entry_count"))
    collision_cells = int(value("collision_cell_count"))
    negative_entries = int(value("negative_entry_count"))
    floor_entries = int(value("floor_repair_entry_count"))
    repaired_cells = int(value("repaired_cell_count"))
    return {
        "shakhov_positivity_method": np.array(
            "floor_then_four_moment_exponential_reprojection"
        ),
        "shakhov_candidate_entry_count": np.array(candidate_entries),
        "shakhov_collision_cell_count": np.array(collision_cells),
        "shakhov_negative_entry_count": np.array(negative_entries),
        "shakhov_floor_repair_entry_count": np.array(floor_entries),
        "shakhov_repaired_cell_count": np.array(repaired_cells),
        "shakhov_negative_entry_fraction": np.array(
            negative_entries / max(candidate_entries, 1)
        ),
        "shakhov_floor_repair_entry_fraction": np.array(
            floor_entries / max(candidate_entries, 1)
        ),
        "shakhov_repaired_cell_fraction": np.array(
            repaired_cells / max(collision_cells, 1)
        ),
        "shakhov_minimum_unrepaired_value": np.array(
            float(value("minimum_unrepaired_value"))
        ),
        "shakhov_maximum_pre_repair_invariant_relative_error": np.array(
            float(value("maximum_pre_repair_invariant_relative_error"))
        ),
        "shakhov_maximum_post_repair_invariant_relative_error": np.array(
            float(value("maximum_post_repair_invariant_relative_error"))
        ),
        "shakhov_maximum_repair_heat_flux_relative_change": np.array(
            float(value("maximum_repair_heat_flux_relative_change"))
        ),
        "shakhov_maximum_post_repair_four_moment_relative_error": np.array(
            float(value("maximum_post_repair_four_moment_relative_error"))
        ),
    }


def recenter_metadata(diagnostics):
    return {
        "recenter_count": np.array(diagnostics["count"]),
        "recenter_cumulative_signed_shift": np.array(
            diagnostics["cumulative_signed_shift"]
        ),
        "recenter_cumulative_absolute_shift": np.array(
            diagnostics["cumulative_absolute_shift"]
        ),
        "recenter_maximum_absolute_shift": np.array(
            diagnostics["maximum_absolute_shift"]
        ),
    }


def restart_config(args):
    """Return the physics and discretization fields that must match on restart."""

    return {
        "M1": float(args.M1),
        "gamma": float(args.gamma),
        "rho1": float(args.rho1),
        "T1": float(args.T1),
        "xhalf_mfp": float(args.xhalf_mfp),
        "nx": int(args.nx),
        "nvx": int(args.nvx),
        "nvy": int(args.nvy),
        "nvz": int(args.nvz),
        "vmax": float(args.vmax),
        "grid_mode": str(args.grid_mode),
        "cfl": float(args.cfl),
        "corr_iters": int(args.corr_iters),
        "collision_model": str(args.collision_model),
        "prandtl": float(args.prandtl),
        "viscosity_exponent": (
            None
            if args.viscosity_exponent is None
            else float(args.viscosity_exponent)
        ),
        "dtype": str(args.dtype),
    }


def _cpu_array(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def atomic_save_restart_checkpoint(
    path,
    f,
    completed_step,
    args,
    temporal,
    positivity_diagnostics,
    shift_diagnostics,
    last_rho,
):
    """Atomically save everything required to continue the time integration."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    temporal_state = temporal.state_dict()
    previous = temporal_state["previous"]
    data = {
        "restart_version": np.array(RESTART_VERSION),
        "completed_step": np.array(int(completed_step)),
        "target_steps": np.array(int(args.steps)),
        "restart_config_json": np.array(
            json.dumps(restart_config(args), sort_keys=True)
        ),
        "f": _cpu_array(f),
        "last_rho": (
            np.empty(0, dtype=np.float64)
            if last_rho is None
            else _cpu_array(last_rho)
        ),
        "temporal_consecutive_passes": np.array(
            int(temporal_state["consecutive_passes"])
        ),
        "temporal_history_json": np.array(
            json.dumps(temporal_state["history"], separators=(",", ":"))
        ),
        **shakhov_positivity_metadata(positivity_diagnostics),
        **recenter_metadata(shift_diagnostics),
    }
    if previous is not None:
        for key, value in previous.items():
            data[f"temporal_previous_{key}"] = np.asarray(value)

    with temporary.open("wb") as stream:
        np.savez(stream, **data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    print(
        f"[checkpoint saved] {path} step={int(completed_step)}",
        flush=True,
    )


def _restart_scalar(data, key):
    return np.asarray(data[key]).reshape(()).item()


def _validate_restart_config(saved, expected):
    if set(saved) != set(expected):
        raise ValueError("Restart configuration fields do not match this solver")
    for key, expected_value in expected.items():
        saved_value = saved[key]
        if isinstance(expected_value, float):
            if not np.isclose(saved_value, expected_value, rtol=0.0, atol=1.0e-14):
                raise ValueError(
                    f"Restart mismatch for {key}: {saved_value} != {expected_value}"
                )
        elif saved_value != expected_value:
            raise ValueError(
                f"Restart mismatch for {key}: {saved_value} != {expected_value}"
            )


def load_restart_checkpoint(
    path,
    args,
    device,
    dtype,
    temporal,
    positivity_diagnostics,
    shift_diagnostics,
):
    """Load and validate an atomic restart checkpoint."""

    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        version = int(_restart_scalar(data, "restart_version"))
        if version != RESTART_VERSION:
            raise ValueError(
                f"Unsupported restart version {version}; expected {RESTART_VERSION}"
            )
        saved_config = json.loads(str(_restart_scalar(data, "restart_config_json")))
        _validate_restart_config(saved_config, restart_config(args))

        completed_step = int(_restart_scalar(data, "completed_step"))
        target_steps = int(_restart_scalar(data, "target_steps"))
        if target_steps != args.steps:
            raise ValueError(
                f"Restart target steps {target_steps} != requested {args.steps}"
            )
        if not 0 <= completed_step <= args.steps:
            raise ValueError(
                f"Restart step {completed_step} is outside [0, {args.steps}]"
            )
        expected_shape = (args.nx, args.nvx * args.nvy * args.nvz)
        saved_f = np.asarray(data["f"])
        if saved_f.shape != expected_shape:
            raise ValueError(
                f"Restart distribution shape {saved_f.shape} != {expected_shape}"
            )
        if not np.all(np.isfinite(saved_f)):
            raise ValueError("Restart distribution contains non-finite values")
        f = torch.as_tensor(saved_f.copy(), device=device, dtype=dtype)

        previous = {}
        for key in ("rho", "ux", "T", "qx", "sig", "M300", "M400neq"):
            restart_key = f"temporal_previous_{key}"
            if restart_key in data:
                previous[key] = np.asarray(data[restart_key]).copy()
        temporal.load_state_dict(
            {
                "previous": previous or None,
                "consecutive_passes": int(
                    _restart_scalar(data, "temporal_consecutive_passes")
                ),
                "history": json.loads(
                    str(_restart_scalar(data, "temporal_history_json"))
                ),
            }
        )

        if positivity_diagnostics is not None:
            integer_keys = {
                "candidate_entry_count": "shakhov_candidate_entry_count",
                "collision_cell_count": "shakhov_collision_cell_count",
                "negative_entry_count": "shakhov_negative_entry_count",
                "floor_repair_entry_count": "shakhov_floor_repair_entry_count",
                "repaired_cell_count": "shakhov_repaired_cell_count",
            }
            float_keys = {
                "minimum_unrepaired_value": "shakhov_minimum_unrepaired_value",
                "maximum_pre_repair_invariant_relative_error": (
                    "shakhov_maximum_pre_repair_invariant_relative_error"
                ),
                "maximum_post_repair_invariant_relative_error": (
                    "shakhov_maximum_post_repair_invariant_relative_error"
                ),
                "maximum_repair_heat_flux_relative_change": (
                    "shakhov_maximum_repair_heat_flux_relative_change"
                ),
                "maximum_post_repair_four_moment_relative_error": (
                    "shakhov_maximum_post_repair_four_moment_relative_error"
                ),
            }
            for target_key, source_key in integer_keys.items():
                value = int(_restart_scalar(data, source_key))
                current = positivity_diagnostics[target_key]
                if isinstance(current, torch.Tensor):
                    current.fill_(value)
                else:
                    positivity_diagnostics[target_key] = value
            for target_key, source_key in float_keys.items():
                positivity_diagnostics[target_key].fill_(
                    float(_restart_scalar(data, source_key))
                )

        shift_diagnostics.update(
            {
                "count": int(_restart_scalar(data, "recenter_count")),
                "cumulative_signed_shift": float(
                    _restart_scalar(data, "recenter_cumulative_signed_shift")
                ),
                "cumulative_absolute_shift": float(
                    _restart_scalar(data, "recenter_cumulative_absolute_shift")
                ),
                "maximum_absolute_shift": float(
                    _restart_scalar(data, "recenter_maximum_absolute_shift")
                ),
            }
        )
        saved_last_rho = np.asarray(data["last_rho"])
        last_rho = (
            None
            if saved_last_rho.size == 0
            else torch.as_tensor(
                saved_last_rho.copy(), device=device, dtype=dtype
            )
        )

    print(f"[restart loaded] {path} step={completed_step}", flush=True)
    return f, completed_step, last_rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ref/standing_M2_conservative_hmom_dvm.npz")
    ap.add_argument("--fig", default="figures/standing_M2_conservative_hmom_dvm_profiles.png")
    ap.add_argument("--M1", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=5.0/3.0)
    ap.add_argument("--rho1", type=float, default=1.0)
    ap.add_argument("--T1", type=float, default=1.0)
    ap.add_argument("--xhalf-mfp", type=float, default=30.0)
    ap.add_argument("--nx", type=int, default=1200)
    ap.add_argument("--nvx", type=int, default=48)
    ap.add_argument("--nvy", type=int, default=18)
    ap.add_argument("--nvz", type=int, default=18)
    ap.add_argument("--vmax", type=float, default=12.0)
    ap.add_argument("--grid-mode", choices=("uniform", "composite"), default="uniform")
    ap.add_argument("--grid-gauss-order", type=int, default=3)
    ap.add_argument("--grid-core-sigma", type=float, default=4.0)
    ap.add_argument("--grid-tail-sigma", type=float, default=6.0)
    ap.add_argument("--grid-interval-sigma", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--cfl", type=float, default=0.75)
    ap.add_argument("--center-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=1500)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Atomic full-state checkpoint written during long calculations.",
    )
    ap.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Write a full-state checkpoint every N steps; zero disables periodic writes.",
    )
    ap.add_argument(
        "--restart",
        type=Path,
        default=None,
        help="Continue from a full-state checkpoint produced by this solver.",
    )
    ap.add_argument("--temporal-macro-tol", type=float, default=0.0)
    ap.add_argument("--temporal-noneq-tol", type=float, default=0.0)
    ap.add_argument("--temporal-required-checks", type=int, default=0)
    ap.add_argument("--temporal-min-step-fraction", type=float, default=0.5)
    ap.add_argument(
        "--stop-when-converged",
        action="store_true",
        help="Stop at the first saved state that passes the temporal gate.",
    )
    ap.add_argument("--corr-iters", type=int, default=4)
    ap.add_argument("--x-chunk", type=int, default=64)
    ap.add_argument(
        "--collision-model", choices=("bgk", "shakhov"), default="bgk"
    )
    ap.add_argument(
        "--prandtl",
        type=float,
        default=1.0,
        help="Prandtl number; use 2/3 for monatomic Shakhov calculations.",
    )
    ap.add_argument(
        "--viscosity-exponent",
        type=float,
        default=None,
        help=(
            "Use local tau=(T/T1)^phi*(p1/p). For hard-sphere viscosity use "
            "--viscosity-exponent 0.5; omit for the historical constant-tau run."
        ),
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()

    if args.viscosity_exponent is not None and args.viscosity_exponent < 0.0:
        ap.error("--viscosity-exponent must be nonnegative")
    if args.prandtl <= 0.0:
        ap.error("--prandtl must be positive")
    if args.collision_model == "bgk" and not np.isclose(args.prandtl, 1.0):
        ap.error("BGK requires --prandtl 1; use --collision-model shakhov otherwise")
    if args.temporal_required_checks < 0:
        ap.error("--temporal-required-checks must be nonnegative")
    if not 0.0 <= args.temporal_min_step_fraction <= 1.0:
        ap.error("--temporal-min-step-fraction must be between 0 and 1")
    if args.temporal_required_checks > 0 and (
        args.temporal_macro_tol <= 0.0 or args.temporal_noneq_tol <= 0.0
    ):
        ap.error("positive temporal tolerances are required when the temporal gate is enabled")
    if args.checkpoint_every < 0:
        ap.error("--checkpoint-every must be nonnegative")
    if args.checkpoint_every > 0 and args.checkpoint is None:
        ap.error("--checkpoint is required when --checkpoint-every is positive")
    if args.restart is not None and not args.restart.is_file():
        ap.error(f"restart checkpoint does not exist: {args.restart}")

    global _checkpoint_requested, _checkpoint_signal
    _checkpoint_requested = False
    _checkpoint_signal = None
    if args.checkpoint is not None:
        signal.signal(signal.SIGUSR1, request_checkpoint)
        signal.signal(signal.SIGTERM, request_checkpoint)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32

    print(f"[device] {device}, dtype={dtype}", flush=True)

    states = normal_shock_states(args.M1, args.gamma, args.rho1, args.T1)
    print("[states]", states, flush=True)
    relaxation_model = (
        "constant_tau_1"
        if args.viscosity_exponent is None
        else "local_tau_mu_over_p"
    )
    physics_metadata = {
        "collision_model": np.array(
            "Shakhov" if args.collision_model == "shakhov" else "BGK"
        ),
        "prandtl": np.array(args.prandtl),
        "relaxation_model": np.array(relaxation_model),
        "viscosity_exponent": np.array(
            np.nan if args.viscosity_exponent is None else args.viscosity_exponent
        ),
        "rho_reference": np.array(args.rho1),
        "temperature_reference": np.array(args.T1),
        "coordinate_native": np.array("x_rho1_sqrt_RT1_over_mu1"),
        "viscosity_law": np.array("mu/mu1=(T/T1)^phi"),
        "relaxation_law": np.array("tau/tau1=(T/T1)^phi*(p1/p)"),
        "shakhov_discretization": np.array(
            "invariant_projected_exact_heat_mode_with_positive_four_moment_repair"
            if args.collision_model == "shakhov"
            else "not_applicable"
        ),
    }
    print(
        f"[collision] {args.collision_model}, Pr={args.prandtl:.12g}, "
        f"relaxation={relaxation_model}, phi={args.viscosity_exponent}",
        flush=True,
    )
    print(
        "[transport law] mu/mu1=(T/T1)^phi; "
        "tau/tau1=(T/T1)^phi*(p1/p)",
        flush=True,
    )

    if args.grid_mode == "composite":
        grid_spec = CompositeGridSpec(
            gauss_order=args.grid_gauss_order,
            core_sigma=args.grid_core_sigma,
            tail_sigma=args.grid_tail_sigma,
            interval_sigma=args.grid_interval_sigma,
        )
        axis_nodes, axis_weights = composite_velocity_quadrature(states, grid_spec)
        grid_info = grid_metadata(axis_nodes, grid_spec)
        v, v2, w = make_vgrid(
            args.nvx, args.nvy, args.nvz, args.vmax, device, dtype,
            axis_nodes=axis_nodes, axis_weights=axis_weights,
        )
    else:
        axis_nodes = axis_weights = None
        grid_info = {
            "mode": "uniform", "shape": [args.nvx, args.nvy, args.nvz],
            "velocity_count": args.nvx * args.nvy * args.nvz, "vmax": args.vmax,
        }
        v, v2, w = make_vgrid(args.nvx, args.nvy, args.nvz, args.vmax, device, dtype)
    print(f"[vgrid] {grid_info}", flush=True)

    ML = state_maxwellian(v, v2, w, states["rho1"], states["u1"], states["T1"])
    MR = state_maxwellian(v, v2, w, states["rho2"], states["u2"], states["T2"])

    for name, M in [("left", ML), ("right", MR)]:
        rho, ux, T, qx, sig = moments(M[None, :], v, v2, w)
        print(
            f"[quad check] {name}: rho={float(rho):.8f}, ux={float(ux):.8f}, "
            f"T={float(T):.8f}, q={float(qx):.3e}, sig={float(sig):.3e}",
            flush=True
        )

    x = torch.linspace(-args.xhalf_mfp, args.xhalf_mfp, args.nx, device=device, dtype=dtype)
    dx = float((x[1]-x[0]).detach().cpu())
    vmax_streamwise = float(torch.max(torch.abs(v[:, 0])).detach().cpu())
    dt = args.cfl * dx / vmax_streamwise
    print(f"[x] [-{args.xhalf_mfp},{args.xhalf_mfp}], nx={args.nx}, dx={dx:.4e}, vmax_x={vmax_streamwise:.4e}, dt={dt:.4e}", flush=True)

    H = 0.5*(1.0 + torch.tanh(x/3.0))
    rho0 = (1-H)*states["rho1"] + H*states["rho2"]
    ux0 = (1-H)*states["u1"] + H*states["u2"]
    T0 = (1-H)*states["T1"] + H*states["T2"]

    rho_mid = 0.5*(states["rho1"] + states["rho2"])

    running_out = str(Path(args.out).with_name(Path(args.out).stem + "_running.npz"))
    temporal = TemporalConvergenceTracker(
        macro_tolerance=args.temporal_macro_tol,
        noneq_tolerance=args.temporal_noneq_tol,
        required_consecutive_checks=args.temporal_required_checks,
        min_step=int(np.ceil(args.temporal_min_step_fraction * args.steps)),
    )
    positivity_diagnostics = (
        new_shakhov_positivity_diagnostics(device, dtype)
        if args.collision_model == "shakhov"
        else None
    )
    shift_diagnostics = {
        "count": 0,
        "cumulative_signed_shift": 0.0,
        "cumulative_absolute_shift": 0.0,
        "maximum_absolute_shift": 0.0,
    }

    if args.restart is not None:
        f, completed_step, last_rho = load_restart_checkpoint(
            args.restart,
            args,
            device,
            dtype,
            temporal,
            positivity_diagnostics,
            shift_diagnostics,
        )
    else:
        f = conservative_discrete_maxwellian_chunked(
            v,
            v2,
            w,
            rho0,
            ux0,
            T0,
            niter=args.corr_iters,
            x_chunk=args.x_chunk,
        )
        completed_step = 0
        last_rho = None

    def record_recenter(shift):
        if abs(shift) <= 1.0e-10:
            return
        shift_diagnostics["count"] += 1
        shift_diagnostics["cumulative_signed_shift"] += float(shift)
        shift_diagnostics["cumulative_absolute_shift"] += abs(float(shift))
        shift_diagnostics["maximum_absolute_shift"] = max(
            shift_diagnostics["maximum_absolute_shift"], abs(float(shift))
        )

    first_step = completed_step + 1
    if args.stop_when_converged and temporal.converged:
        print(
            f"[restart] temporal gate already passed at step {completed_step}; "
            "skipping further time steps",
            flush=True,
        )
        first_step = args.steps + 1

    for step in range(first_step, args.steps + 1):
        completed_step = step
        stop_after_step = False
        # The native coordinate is x_tilde=x*rho1*sqrt(R*T1)/mu1, so tau1=1.
        # With a viscosity exponent, tau varies locally as mu(T)/p.
        if args.collision_model == "shakhov":
            f = advance_shakhov_chunked(
                f, ML, MR, v, v2, w, dx, dt,
                prandtl=args.prandtl,
                corr_iters=args.corr_iters, x_chunk=args.x_chunk,
                viscosity_exponent=args.viscosity_exponent,
                rho_ref=args.rho1,
                temperature_ref=args.T1,
                positivity_diagnostics=positivity_diagnostics,
            )
        else:
            f = advance_bgk_chunked(
                f, ML, MR, v, v2, w, dx, dt,
                corr_iters=args.corr_iters, x_chunk=args.x_chunk,
                viscosity_exponent=args.viscosity_exponent,
                rho_ref=args.rho1,
                temperature_ref=args.T1,
            )

        if step % args.center_every == 0:
            rho, ux, T, qx, sig = moments_chunked(f, v, v2, w, args.x_chunk)
            xs = find_crossing(x, rho, rho_mid)
            if abs(xs) > 1.0e-10:
                record_recenter(xs)
                f = recenter_f(f, x, xs, ML, MR)

        if step == 1 or step % args.save_every == 0 or step == args.steps:
            rho, ux, T, qx, sig = moments_chunked(f, v, v2, w, args.x_chunk)
            xs = find_crossing(x, rho, rho_mid)

            maxdrho = 0.0
            if last_rho is not None:
                maxdrho = float(torch.max(torch.abs(rho-last_rho)).detach().cpu())
            last_rho = rho.detach().clone()

            print(
                f"[step] {step:7d}/{args.steps} center={xs:+.4e} "
                f"rhoL={float(rho[0]):.6f} rhoR={float(rho[-1]):.6f} "
                f"uL={float(ux[0]):.6f} uR={float(ux[-1]):.6f} "
                f"TL={float(T[0]):.6f} TR={float(T[-1]):.6f} "
                f"maxdrho={maxdrho:.3e}",
                flush=True
            )

            x_mfp = x.detach().cpu().numpy()
            x_scaled = x_mfp/(2.0*args.xhalf_mfp)
            extra = higher_moments(
                f, v, v2, w, rho, ux, T, qx, sig,
                chunk=args.x_chunk, prandtl=args.prandtl,
            )
            temporal_entry = temporal.update(
                step,
                {
                    "rho": rho,
                    "ux": ux,
                    "T": T,
                    "qx": extra["qx_neq_discrete"],
                    "sig": extra["sig_neq_discrete"],
                    "M300": extra["M300_neq"],
                    "M400neq": extra["M400_neq"],
                },
            )
            print(
                "[temporal] "
                f"eligible={temporal_entry['eligible']} "
                f"macro={temporal_entry['macro_relative_l2_max']} "
                f"noneq={temporal_entry['noneq_relative_l2_max']} "
                f"streak={temporal_entry['consecutive_passes']}/"
                f"{args.temporal_required_checks} converged={temporal.converged}",
                flush=True,
            )
            positivity_metadata = shakhov_positivity_metadata(
                positivity_diagnostics
            )
            if positivity_metadata:
                print(
                    "[positivity] "
                    f"negative_entries={int(positivity_metadata['shakhov_negative_entry_count'])} "
                    f"floor_entries={int(positivity_metadata['shakhov_floor_repair_entry_count'])} "
                    f"repaired_cells={int(positivity_metadata['shakhov_repaired_cell_count'])} "
                    f"min_candidate={float(positivity_metadata['shakhov_minimum_unrepaired_value']):.3e} "
                    f"pre_inv={float(positivity_metadata['shakhov_maximum_pre_repair_invariant_relative_error']):.3e} "
                    f"post_inv={float(positivity_metadata['shakhov_maximum_post_repair_invariant_relative_error']):.3e} "
                    f"q_change={float(positivity_metadata['shakhov_maximum_repair_heat_flux_relative_change']):.3e} "
                    f"post_four={float(positivity_metadata['shakhov_maximum_post_repair_four_moment_relative_error']):.3e}",
                    flush=True,
                )
            checkpoint_metadata = {
                **temporal.metadata(step),
                **physics_metadata,
                **positivity_metadata,
                **recenter_metadata(shift_diagnostics),
            }
            save_npz(
                running_out, x_scaled, x_mfp, rho, ux, T, qx, sig, states,
                args.xhalf_mfp, extra, checkpoint_metadata,
            )
            stop_after_step = bool(args.stop_when_converged and temporal.converged)

        periodic_checkpoint = bool(
            args.checkpoint is not None
            and args.checkpoint_every > 0
            and step % args.checkpoint_every == 0
        )
        if args.checkpoint is not None and (
            periodic_checkpoint or _checkpoint_requested
        ):
            atomic_save_restart_checkpoint(
                args.checkpoint,
                f,
                step,
                args,
                temporal,
                positivity_diagnostics,
                shift_diagnostics,
                last_rho,
            )
        if _checkpoint_requested:
            print(
                f"[checkpoint] safe exit after {_checkpoint_signal} at step {step}",
                flush=True,
            )
            raise SystemExit(CHECKPOINT_EXIT_CODE)
        if stop_after_step:
            print(
                f"[temporal] stopping after certified convergence at step {step}",
                flush=True,
            )
            break

    if args.checkpoint is not None:
        atomic_save_restart_checkpoint(
            args.checkpoint,
            f,
            completed_step,
            args,
            temporal,
            positivity_diagnostics,
            shift_diagnostics,
            last_rho,
        )

    rho, ux, T, qx, sig = moments_chunked(f, v, v2, w, args.x_chunk)
    xs = find_crossing(x, rho, rho_mid)
    record_recenter(xs)
    f = recenter_f(f, x, xs, ML, MR)
    rho, ux, T, qx, sig = moments_chunked(f, v, v2, w, args.x_chunk)

    x_mfp = x.detach().cpu().numpy()
    x_scaled = x_mfp/(2.0*args.xhalf_mfp)
    extra = higher_moments(
        f, v, v2, w, rho, ux, T, qx, sig,
        chunk=args.x_chunk, prandtl=args.prandtl,
    )


    # -------------------------------------------------------------------------
    # Sparse DVM velocity-distribution anchors for PINN micro-anchoring.
    # Saved at the final DVM state, from the main scope where F and velocity
    # grid variables exist.
    # -------------------------------------------------------------------------
    try:
        from dvm_micro_anchor_utils import save_micro_anchors_from_locals
        _micro_out = str(args.out).replace(".npz", "_microanchors.npz")
        _lv = locals()
        print("[micro-anchor scope keys]", sorted([k for k in _lv.keys() if k in ["f","F","Fn","v","vx","vy","vz","cx","cy","cz","w","ww","weights","x","x_mfp","x_scaled","rho","ux","T"]]), flush=True)
        save_micro_anchors_from_locals(
            _lv,
            out=_micro_out,
            x_targets=(-8.0, -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0),
            n_micro_per_x=512,
        )
    except Exception as e:
        print("[micro-anchor skipped]", repr(e), flush=True)


    # -------------------------------------------------------------------------
    # Save full DVM state once, so future micro-anchor selections do not require
    # rerunning the whole DVM calculation.
    # -------------------------------------------------------------------------
    try:
        def _np_cpu(a):
            if isinstance(a, torch.Tensor):
                return a.detach().cpu().numpy()
            return np.asarray(a)

        _full_out = str(args.out).replace(".npz", "_fullstate.npz")

        np.savez(
            _full_out,
            x=_np_cpu(x),
            x_scaled=_np_cpu(x_scaled),
            x_tilde=_np_cpu(x_mfp),
            x_mfp=_np_cpu(x_mfp),
            f=_np_cpu(f),
            v=_np_cpu(v),
            w=_np_cpu(w),
            rho=_np_cpu(rho),
            ux=_np_cpu(ux),
            T=_np_cpu(T),
            qx=_np_cpu(extra.get("qx_neq_discrete", qx)),
            qx_raw=_np_cpu(qx),
            sig=_np_cpu(extra.get("sig_neq_discrete", sig)),
            sig_raw=_np_cpu(sig),
            states=np.array([states], dtype=object),
            grid_metadata_json=np.array(json.dumps(grid_info)),
            **temporal.metadata(completed_step),
            **physics_metadata,
            **shakhov_positivity_metadata(positivity_diagnostics),
            **recenter_metadata(shift_diagnostics),
            **(
                {
                    "vx_nodes": axis_nodes[0], "vy_nodes": axis_nodes[1], "vz_nodes": axis_nodes[2],
                    "vx_weights": axis_weights[0], "vy_weights": axis_weights[1], "vz_weights": axis_weights[2],
                }
                if axis_nodes is not None else {}
            ),
        )
        print(f"[fullstate saved] {_full_out}", flush=True)
    except Exception as e:
        print("[fullstate skipped]", repr(e), flush=True)

    final_metadata = {
        **temporal.metadata(completed_step),
        **physics_metadata,
        **shakhov_positivity_metadata(positivity_diagnostics),
        **recenter_metadata(shift_diagnostics),
    }
    save_npz(
        args.out, x_scaled, x_mfp, rho, ux, T, qx, sig, states,
        args.xhalf_mfp, extra, final_metadata,
    )
    plot_basic(args.out, args.fig)


if __name__ == "__main__":
    main()
