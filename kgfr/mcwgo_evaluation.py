from __future__ import annotations

"""Common full-quadrature evaluation for MCWGO comparison methods."""

from typing import Dict, Iterable

import numpy as np
import torch
from torch import nn

from .data import ShockFullState
from .mcwgo import project_discrete_rho_u_temperature


class FixedMachConditionalDecoder(nn.Module):
    """Expose a conditional KGFR model as a single-state ``model(z)`` decoder."""

    def __init__(self, model: nn.Module, normalized_mach: float) -> None:
        super().__init__()
        self.model = model
        self.normalized_mach = float(normalized_mach)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.model(self.normalized_mach, z)


def relative_l2(prediction: np.ndarray, reference: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    denominator = float(np.linalg.norm(reference))
    if denominator <= 1.0e-300:
        return float("nan")
    return float(np.linalg.norm(prediction - reference) / denominator)


def _row_moments(f: np.ndarray, v: np.ndarray, w: np.ndarray) -> Dict[str, float]:
    fw = np.asarray(f, dtype=np.float64) * np.asarray(w, dtype=np.float64)
    rho = max(float(fw.sum()), 1.0e-300)
    mean = fw @ np.asarray(v, dtype=np.float64) / rho
    centered = np.asarray(v, dtype=np.float64) - mean[None, :]
    c2 = np.sum(centered * centered, axis=1)
    cx = centered[:, 0]
    temperature = float(np.sum(fw * c2) / (3.0 * rho))
    sxx_raw = float(np.sum(fw * cx * cx))
    m400 = float(np.sum(fw * cx**4))
    return {
        "rho": rho,
        "ux": float(mean[0]),
        "uy": float(mean[1]),
        "uz": float(mean[2]),
        "T": temperature,
        "qx": float(0.5 * np.sum(fw * c2 * cx)),
        "sig": sxx_raw - rho * temperature,
        "M300": float(np.sum(fw * cx**3)),
        "M400": m400,
        "M400neq": m400 - 3.0 * rho * temperature**2,
    }


def evaluate_decoder(
    model: nn.Module,
    data: ShockFullState,
    keys: Iterable[str] = ("rho", "ux", "T", "qx", "sig", "M300", "M400", "M400neq"),
    x_stride: int = 5,
    velocity_chunk: int = 4096,
    projection_targets: dict[str, np.ndarray] | None = None,
) -> dict:
    """Evaluate phase error and moment profiles with the held-out DVM quadrature.

    ``projection_targets`` may only contain profiles predicted from training
    cases.  The pipeline records their provenance and never passes the held-out
    reference moments to this function.
    """

    requested = list(keys)
    indices = np.arange(0, data.Nx, max(1, int(x_stride)), dtype=np.int64)
    predictions = {key: np.zeros(len(indices), dtype=np.float64) for key in requested}
    references: dict[str, np.ndarray] = {}
    for key in requested:
        normalized = "sig" if key == "sigma_xx" else key
        if normalized in data.moment_ref:
            references[key] = np.asarray(data.moment_ref[normalized][indices], dtype=np.float64)

    device = next(model.parameters()).device
    velocity_norm = torch.from_numpy(data.v_norm).to(device=device)
    phase_numerator = 0.0
    phase_denominator = 0.0
    quadrature_numerator = 0.0
    quadrature_denominator = 0.0
    projection_failures = 0
    projection_residual = 0.0
    model.eval()
    with torch.no_grad():
        for row, ix in enumerate(indices):
            values = np.empty(data.Nv, dtype=np.float64)
            x_value = float(data.x_norm[ix])
            for start in range(0, data.Nv, max(1, int(velocity_chunk))):
                end = min(data.Nv, start + max(1, int(velocity_chunk)))
                z = torch.empty((end - start, 4), dtype=velocity_norm.dtype, device=device)
                z[:, 0] = x_value
                z[:, 1:] = velocity_norm[start:end]
                logf = model(z)
                values[start:end] = torch.exp(torch.clamp(logf, -90.0, 30.0)).cpu().double().numpy()

            if projection_targets is not None:
                values, status = project_discrete_rho_u_temperature(
                    values,
                    data.v,
                    data.w,
                    target_rho=float(projection_targets["rho"][ix]),
                    target_ux=float(projection_targets["ux"][ix]),
                    target_temperature=float(projection_targets["T"][ix]),
                )
                projection_failures += int(not status["converged"])
                projection_residual = max(projection_residual, float(status["relative_residual"]))

            reference_f = np.asarray(data.f[ix], dtype=np.float64)
            delta = values - reference_f
            phase_numerator += float(np.dot(delta, delta))
            phase_denominator += float(np.dot(reference_f, reference_f))
            quadrature_numerator += float(np.sum(data.w.astype(np.float64) * delta * delta))
            quadrature_denominator += float(np.sum(data.w.astype(np.float64) * reference_f * reference_f))
            moments = _row_moments(values, data.v, data.w)
            for key in requested:
                normalized = "sig" if key == "sigma_xx" else key
                if normalized in moments:
                    predictions[key][row] = moments[normalized]

    errors = {
        key: relative_l2(predictions[key], references[key])
        for key in requested
        if key in references
    }
    output = {
        "x_indices": indices,
        "x": np.asarray(data.x[indices], dtype=np.float64),
        "prediction": predictions,
        "reference": references,
        "moment_relative_l2": errors,
        "phase_relative_l2": float(np.sqrt(phase_numerator / max(phase_denominator, 1.0e-300))),
        "phase_quadrature_relative_l2": float(
            np.sqrt(quadrature_numerator / max(quadrature_denominator, 1.0e-300))
        ),
        "evaluated_x_count": int(len(indices)),
        "projection": {
            "enabled": projection_targets is not None,
            "failure_count": int(projection_failures),
            "max_relative_residual": float(projection_residual),
        },
    }
    return output


def extract_training_profile(data: ShockFullState) -> dict[str, np.ndarray]:
    """Copy only low-order training profiles needed by the RBF moment guide."""

    return {
        "x_normalized": np.asarray(data.x_norm, dtype=np.float64).copy(),
        "rho": np.asarray(data.rho, dtype=np.float64).copy(),
        "ux": np.asarray(data.ux, dtype=np.float64).copy(),
        "T": np.asarray(data.T, dtype=np.float64).copy(),
    }
