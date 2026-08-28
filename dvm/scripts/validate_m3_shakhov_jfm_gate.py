#!/usr/bin/env python
"""Apply reproducible numerical and external-validation gates to the M3 run."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


ERROR_LIMITS = {
    "rho": 0.050,
    "ux": 0.040,
    "T": 0.050,
    "sig": 0.100,
    "qx": 0.100,
    "T(ux)_orbit": 0.040,
}
FLUX_LIMITS = {
    "mass": 0.0075,
    "momentum": 0.0075,
    "energy": 0.0075,
}
POSITIVITY_LIMITS = {
    "post_repair_invariant_relative_error": 1.0e-10,
    "repair_heat_flux_relative_change": 1.0e-4,
    "post_repair_four_moment_relative_error": 1.0e-10,
}


def scalar(data: np.lib.npyio.NpzFile, key: str, default=None):
    if key not in data:
        return default
    return np.asarray(data[key]).reshape(()).item()


def relative_peak_to_peak(values: np.ndarray) -> float:
    denominator = max(abs(float(np.mean(values))), 1.0e-30)
    return float(np.ptp(values) / denominator)


def load_metric_rows(path: Path) -> dict[str, float]:
    with path.open(newline="", encoding="utf-8") as stream:
        return {
            row["field"]: float(row["nrmse_by_benchmark_range"])
            for row in csv.DictReader(stream)
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--moments", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-text", type=Path, required=True)
    args = parser.parse_args()

    metric_values = load_metric_rows(args.metrics)
    checks: list[dict[str, object]] = []

    def add_check(name: str, value, limit, passed: bool, units: str = "") -> None:
        checks.append(
            {
                "name": name,
                "value": value,
                "limit": limit,
                "units": units,
                "passed": bool(passed),
            }
        )

    with np.load(args.moments, allow_pickle=True) as data:
        collision_model = str(scalar(data, "collision_model", "unrecorded"))
        prandtl = float(scalar(data, "prandtl", math.nan))
        phi = float(scalar(data, "viscosity_exponent", math.nan))
        relaxation_model = str(scalar(data, "relaxation_model", "unrecorded"))
        positivity_method = str(
            scalar(data, "shakhov_positivity_method", "unrecorded")
        )
        positivity_post_invariant = float(
            scalar(
                data,
                "shakhov_maximum_post_repair_invariant_relative_error",
                math.nan,
            )
        )
        positivity_heat_flux_change = float(
            scalar(
                data,
                "shakhov_maximum_repair_heat_flux_relative_change",
                math.nan,
            )
        )
        positivity_four_moment_error = float(
            scalar(
                data,
                "shakhov_maximum_post_repair_four_moment_relative_error",
                math.nan,
            )
        )
        positivity_negative_entry_count = scalar(
            data, "shakhov_negative_entry_count", None
        )
        positivity_floor_repair_entry_count = scalar(
            data, "shakhov_floor_repair_entry_count", None
        )
        positivity_repaired_cell_count = scalar(
            data, "shakhov_repaired_cell_count", None
        )
        positivity_minimum_unrepaired_value = scalar(
            data, "shakhov_minimum_unrepaired_value", None
        )
        temporal_converged = bool(scalar(data, "temporal_converged", False))
        completed_steps = int(scalar(data, "temporal_completed_steps", -1))

        add_check(
            "collision_model",
            collision_model,
            "Shakhov",
            collision_model.casefold() == "shakhov",
        )
        add_check(
            "prandtl",
            prandtl,
            2.0 / 3.0,
            math.isclose(prandtl, 2.0 / 3.0, rel_tol=0.0, abs_tol=1.0e-12),
        )
        add_check(
            "viscosity_exponent_phi",
            phi,
            0.5,
            math.isclose(phi, 0.5, rel_tol=0.0, abs_tol=1.0e-12),
        )
        add_check(
            "relaxation_model",
            relaxation_model,
            "local_tau_mu_over_p",
            relaxation_model == "local_tau_mu_over_p",
        )
        add_check(
            "shakhov_positivity_method",
            positivity_method,
            "floor_then_four_moment_exponential_reprojection",
            positivity_method
            == "floor_then_four_moment_exponential_reprojection",
        )
        add_check(
            "post_repair_invariant_relative_error",
            positivity_post_invariant,
            POSITIVITY_LIMITS["post_repair_invariant_relative_error"],
            math.isfinite(positivity_post_invariant)
            and positivity_post_invariant
            <= POSITIVITY_LIMITS["post_repair_invariant_relative_error"],
            "relative",
        )
        add_check(
            "repair_heat_flux_relative_change",
            positivity_heat_flux_change,
            POSITIVITY_LIMITS["repair_heat_flux_relative_change"],
            math.isfinite(positivity_heat_flux_change)
            and positivity_heat_flux_change
            <= POSITIVITY_LIMITS["repair_heat_flux_relative_change"],
            "relative",
        )
        add_check(
            "post_repair_four_moment_relative_error",
            positivity_four_moment_error,
            POSITIVITY_LIMITS[
                "post_repair_four_moment_relative_error"
            ],
            math.isfinite(positivity_four_moment_error)
            and positivity_four_moment_error
            <= POSITIVITY_LIMITS[
                "post_repair_four_moment_relative_error"
            ],
            "relative",
        )
        add_check(
            "temporal_convergence",
            temporal_converged,
            True,
            temporal_converged,
        )

        rho = np.asarray(data["rho"], dtype=float)
        ux = np.asarray(data["ux"], dtype=float)
        temperature = np.asarray(data["T"], dtype=float)
        qx = np.asarray(data["qx"], dtype=float)
        sig_key = "sig" if "sig" in data else "sigma_xx"
        sig = np.asarray(data[sig_key], dtype=float)
        fields = (rho, ux, temperature, qx, sig)
        finite = all(np.isfinite(field).all() for field in fields)
        add_check("finite_output_fields", finite, True, finite)

        # Exclude two percent at each far-field boundary, where the half-range
        # inflow condition creates a small first-order boundary stencil effect.
        edge = max(2, int(math.ceil(0.02 * rho.size)))
        interior = slice(edge, -edge)
        pressure = rho * temperature
        fluxes = {
            "mass": rho * ux,
            "momentum": rho * ux**2 + pressure + sig,
            "energy": ux * (0.5 * rho * ux**2 + 2.5 * pressure + sig) + qx,
        }
        flux_variations = {
            name: relative_peak_to_peak(values[interior])
            for name, values in fluxes.items()
        }
        for name, value in flux_variations.items():
            add_check(
                f"{name}_flux_peak_to_peak",
                value,
                FLUX_LIMITS[name],
                value <= FLUX_LIMITS[name],
                "relative",
            )

    for field, limit in ERROR_LIMITS.items():
        if field not in metric_values:
            add_check(f"external_nrmse_{field}", None, limit, False, "relative")
            continue
        value = metric_values[field]
        add_check(
            f"external_nrmse_{field}", value, limit, value <= limit, "relative"
        )

    passed = all(check["passed"] for check in checks)
    report = {
        "status": "PASS" if passed else "FAIL",
        "completed_steps": completed_steps,
        "physics": {
            "collision_model": collision_model,
            "prandtl": prandtl,
            "viscosity_law": "mu/mu1=(T/T1)^0.5",
            "relaxation_law": "tau/tau1=(T/T1)^0.5*(p1/p)",
        },
        "external_error_limits": ERROR_LIMITS,
        "flux_limits": FLUX_LIMITS,
        "positivity_limits": POSITIVITY_LIMITS,
        "positivity_diagnostics": {
            "method": positivity_method,
            "negative_entry_count": positivity_negative_entry_count,
            "floor_repair_entry_count": positivity_floor_repair_entry_count,
            "repaired_cell_count": positivity_repaired_cell_count,
            "minimum_unrepaired_value": positivity_minimum_unrepaired_value,
            "maximum_post_repair_invariant_relative_error": (
                positivity_post_invariant
            ),
            "maximum_repair_heat_flux_relative_change": (
                positivity_heat_flux_change
            ),
            "maximum_post_repair_four_moment_relative_error": (
                positivity_four_moment_error
            ),
        },
        "checks": checks,
        "scientific_scope": (
            "PASS means the converged Shakhov-DVM solution satisfies the declared "
            "numerical gates and agrees with the digitized hard-sphere DSMC profiles "
            "within the declared tolerances. It does not assert operator identity "
            "between Shakhov and the hard-sphere Boltzmann collision integral."
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"M3 Shakhov/JFM validation gate: {report['status']}",
        f"completed_steps: {completed_steps}",
        "",
    ]
    for check in checks:
        marker = "PASS" if check["passed"] else "FAIL"
        units = f" {check['units']}" if check["units"] else ""
        lines.append(
            f"[{marker}] {check['name']}: value={check['value']}{units}; "
            f"limit/expected={check['limit']}"
        )
    lines.extend(("", report["scientific_scope"]))
    args.out_text.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    raise SystemExit(0 if passed else 2)


if __name__ == "__main__":
    main()
