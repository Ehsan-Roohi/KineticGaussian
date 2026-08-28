#!/usr/bin/env python
"""Replay one production step and audit conservative Shakhov positivity repair."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "dvm" / "src"
sys.path.insert(0, str(SRC))

from dvm_bgk_normal_shock_conservative import (  # noqa: E402
    advance_shakhov_chunked,
    state_maxwellian,
)


POST_INVARIANT_LIMIT = 1.0e-10
HEAT_FLUX_CHANGE_LIMIT = 1.0e-4
FOUR_MOMENT_LIMIT = 1.0e-10


def scalar(data: np.lib.npyio.NpzFile, key: str, default=None):
    if key not in data:
        return default
    return np.asarray(data[key]).reshape(()).item()


def load_states(data: np.lib.npyio.NpzFile) -> dict[str, float]:
    raw = np.asarray(data["states"])
    if raw.dtype == object:
        item = raw.reshape(-1)[0]
        if isinstance(item, dict):
            return {key: float(value) for key, value in item.items()}
    flat = np.asarray(raw, dtype=float).reshape(-1)
    if flat.size != 6:
        raise ValueError("states must contain a dictionary or six numeric values")
    return dict(
        zip(("rho1", "u1", "T1", "rho2", "u2", "T2"), map(float, flat))
    )


def new_diagnostics(device: torch.device, dtype: torch.dtype) -> dict:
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


def value(item):
    if isinstance(item, torch.Tensor):
        return item.detach().cpu().item()
    return item


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fullstate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float64",), default="float64")
    parser.add_argument("--cfl", type=float, default=0.75)
    parser.add_argument("--x-chunk", type=int, default=256)
    parser.add_argument("--corr-iters", type=int, default=5)
    args = parser.parse_args()

    if args.cfl <= 0.0 or args.cfl > 1.0:
        parser.error("--cfl must be in (0, 1]")
    if args.x_chunk <= 0:
        parser.error("--x-chunk must be positive")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    dtype = torch.float64

    with np.load(args.fullstate, allow_pickle=True) as data:
        collision_model = str(scalar(data, "collision_model", "unrecorded"))
        prandtl = float(scalar(data, "prandtl", math.nan))
        phi = float(scalar(data, "viscosity_exponent", math.nan))
        relaxation_model = str(
            scalar(data, "relaxation_model", "unrecorded")
        )
        states = load_states(data)
        x = torch.as_tensor(np.asarray(data["x"], dtype=float), device=device, dtype=dtype)
        f = torch.as_tensor(np.asarray(data["f"], dtype=float), device=device, dtype=dtype)
        v = torch.as_tensor(np.asarray(data["v"], dtype=float), device=device, dtype=dtype)
        w = torch.as_tensor(np.asarray(data["w"], dtype=float), device=device, dtype=dtype)

    if collision_model.casefold() != "shakhov":
        raise ValueError(f"Expected Shakhov fullstate; found {collision_model!r}")
    if not math.isclose(prandtl, 2.0 / 3.0, rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError(f"Expected Pr=2/3; found {prandtl}")
    if not math.isclose(phi, 0.5, rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError(f"Expected phi=0.5; found {phi}")
    if relaxation_model != "local_tau_mu_over_p":
        raise ValueError(
            "Expected local_tau_mu_over_p; found " + repr(relaxation_model)
        )

    v2 = torch.sum(v**2, dim=1)
    ML = state_maxwellian(
        v, v2, w, states["rho1"], states["u1"], states["T1"]
    )
    MR = state_maxwellian(
        v, v2, w, states["rho2"], states["u2"], states["T2"]
    )
    dx = float((x[1] - x[0]).detach().cpu())
    vmax_streamwise = float(torch.max(torch.abs(v[:, 0])).detach().cpu())
    dt = args.cfl * dx / vmax_streamwise
    diagnostics = new_diagnostics(device, dtype)

    _ = advance_shakhov_chunked(
        f,
        ML,
        MR,
        v,
        v2,
        w,
        dx,
        dt,
        prandtl=prandtl,
        corr_iters=args.corr_iters,
        x_chunk=args.x_chunk,
        viscosity_exponent=phi,
        rho_ref=states["rho1"],
        temperature_ref=states["T1"],
        positivity_diagnostics=diagnostics,
    )

    candidate_entries = int(value(diagnostics["candidate_entry_count"]))
    collision_cells = int(value(diagnostics["collision_cell_count"]))
    negative_entries = int(value(diagnostics["negative_entry_count"]))
    floor_entries = int(value(diagnostics["floor_repair_entry_count"]))
    repaired_cells = int(value(diagnostics["repaired_cell_count"]))
    post_invariant = float(
        value(diagnostics["maximum_post_repair_invariant_relative_error"])
    )
    heat_flux_change = float(
        value(diagnostics["maximum_repair_heat_flux_relative_change"])
    )
    four_moment_error = float(
        value(diagnostics["maximum_post_repair_four_moment_relative_error"])
    )
    passed = (
        math.isfinite(post_invariant)
        and post_invariant <= POST_INVARIANT_LIMIT
        and math.isfinite(heat_flux_change)
        and heat_flux_change <= HEAT_FLUX_CHANGE_LIMIT
        and math.isfinite(four_moment_error)
        and four_moment_error <= FOUR_MOMENT_LIMIT
    )
    report = {
        "status": "PASS" if passed else "FAIL",
        "source_fullstate": str(args.fullstate.resolve()),
        "physics": {
            "collision_model": collision_model,
            "prandtl": prandtl,
            "viscosity_exponent": phi,
            "relaxation_model": relaxation_model,
        },
        "step": {"cfl": args.cfl, "dx": dx, "dt": dt},
        "diagnostics": {
            "candidate_entry_count": candidate_entries,
            "collision_cell_count": collision_cells,
            "negative_entry_count": negative_entries,
            "negative_entry_fraction": negative_entries
            / max(candidate_entries, 1),
            "floor_repair_entry_count": floor_entries,
            "floor_repair_entry_fraction": floor_entries
            / max(candidate_entries, 1),
            "repaired_cell_count": repaired_cells,
            "repaired_cell_fraction": repaired_cells / max(collision_cells, 1),
            "minimum_unrepaired_value": float(
                value(diagnostics["minimum_unrepaired_value"])
            ),
            "maximum_pre_repair_invariant_relative_error": float(
                value(
                    diagnostics[
                        "maximum_pre_repair_invariant_relative_error"
                    ]
                )
            ),
            "maximum_post_repair_invariant_relative_error": post_invariant,
            "maximum_repair_heat_flux_relative_change": heat_flux_change,
            "maximum_post_repair_four_moment_relative_error": (
                four_moment_error
            ),
        },
        "limits": {
            "maximum_post_repair_invariant_relative_error": (
                POST_INVARIANT_LIMIT
            ),
            "maximum_repair_heat_flux_relative_change": HEAT_FLUX_CHANGE_LIMIT,
            "maximum_post_repair_four_moment_relative_error": (
                FOUR_MOMENT_LIMIT
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(0 if passed else 2)


if __name__ == "__main__":
    main()
