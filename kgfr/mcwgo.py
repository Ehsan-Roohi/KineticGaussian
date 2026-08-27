from __future__ import annotations

"""Optimal-transport interpolation utilities for positive phase-space GMMs.

The module is intentionally independent of POT/SciPy so that the research
pipeline runs in the same minimal environment as the original KGFR code.
It provides:

* conversion of a trained :class:`PhaseGaussianMixture` into normalized
  Gaussian atoms with integrated masses;
* balanced entropic optimal transport between two atom sets;
* Euclidean/RBF and Bures--Wasserstein GMM interpolants;
* a frozen positive decoder used by the common DVM moment audit; and
* a positivity-preserving discrete exponential tilt for rho/u/T projection.

The exponential projection is an evaluation-time research option.  Its target
profiles must be predicted from training cases only; passing held-out moments
would be data leakage.
"""

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import nn

from .models import PhaseGaussianMixture


_TINY = 1.0e-300


def _symmetric(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + np.swapaxes(matrix, -1, -2))


def _matrix_sqrt(matrix: np.ndarray, inverse: bool = False, floor: float = 1.0e-12) -> np.ndarray:
    values, vectors = np.linalg.eigh(_symmetric(np.asarray(matrix, dtype=np.float64)))
    values = np.maximum(values, floor)
    roots = 1.0 / np.sqrt(values) if inverse else np.sqrt(values)
    return (vectors * roots[None, :]) @ vectors.T


@dataclass(frozen=True)
class GaussianComponents:
    """Normalized-coordinate Gaussian atoms and their integrated masses."""

    means: np.ndarray
    covariances: np.ndarray
    masses: np.ndarray
    total_mass: float

    def __post_init__(self) -> None:
        means = np.asarray(self.means, dtype=np.float64)
        covariances = np.asarray(self.covariances, dtype=np.float64)
        masses = np.asarray(self.masses, dtype=np.float64)
        if means.ndim != 2:
            raise ValueError("means must have shape (N,D)")
        count, dim = means.shape
        if covariances.shape != (count, dim, dim):
            raise ValueError(f"covariances must have shape {(count, dim, dim)}")
        if masses.shape != (count,):
            raise ValueError(f"masses must have shape {(count,)}")
        if count < 1 or not np.all(np.isfinite(means)):
            raise ValueError("at least one finite Gaussian component is required")
        if not np.all(np.isfinite(covariances)):
            raise ValueError("covariances contain non-finite values")
        if np.any(masses < 0.0) or not np.isfinite(masses.sum()) or masses.sum() <= 0.0:
            raise ValueError("component masses must be finite, non-negative, and nonzero")
        if not np.isfinite(self.total_mass) or self.total_mass <= 0.0:
            raise ValueError("total_mass must be finite and positive")

    @property
    def count(self) -> int:
        return int(self.means.shape[0])

    @property
    def dim(self) -> int:
        return int(self.means.shape[1])

    @property
    def probabilities(self) -> np.ndarray:
        mass = np.maximum(np.asarray(self.masses, dtype=np.float64), 0.0)
        return mass / np.maximum(mass.sum(), _TINY)

    def top(self, count: int) -> "GaussianComponents":
        count = max(1, min(int(count), self.count))
        order = np.argsort(self.masses)[-count:][::-1]
        mass = self.masses[order].copy()
        mass *= float(self.total_mass) / np.maximum(mass.sum(), _TINY)
        return GaussianComponents(
            means=self.means[order].copy(),
            covariances=self.covariances[order].copy(),
            masses=mass,
            total_mass=float(self.total_mass),
        )


@torch.no_grad()
def phase_model_to_components(model: PhaseGaussianMixture) -> GaussianComponents:
    """Convert KGFR peak amplitudes to Gaussian atoms with integrated mass."""

    means = model.centers().detach().cpu().double().numpy()
    scales = model.scales().detach().cpu().double().numpy()
    if scales.shape[1] == 1:
        scales = np.repeat(scales, model.dim, axis=1)
    covariances = np.zeros((model.num_kernels, model.dim, model.dim), dtype=np.float64)
    diagonal = scales * scales
    for axis in range(model.dim):
        covariances[:, axis, axis] = diagonal[:, axis]
    if model.variant == "xvx":
        rho = (0.95 * torch.tanh(model.corr_raw)).detach().cpu().double().numpy()
        cross = rho * scales[:, 0] * scales[:, 1]
        covariances[:, 0, 1] = cross
        covariances[:, 1, 0] = cross
    sign, logdet = np.linalg.slogdet(covariances)
    if np.any(sign <= 0.0):
        raise ValueError("trained Gaussian contains a non-positive covariance")
    log_peak = model.log_amp.detach().cpu().double().numpy()
    log_mass = log_peak + 0.5 * model.dim * np.log(2.0 * np.pi) + 0.5 * logdet
    shift = float(np.max(log_mass))
    relative = np.exp(log_mass - shift)
    total = float(np.exp(shift) * relative.sum())
    masses = total * relative / relative.sum()
    return GaussianComponents(means, covariances, masses, total)


def _components_to_log_peaks(components: GaussianComponents) -> np.ndarray:
    sign, logdet = np.linalg.slogdet(components.covariances)
    if np.any(sign <= 0.0):
        raise ValueError("interpolated covariance is not positive definite")
    return (
        np.log(np.maximum(components.masses, _TINY))
        - 0.5 * components.dim * np.log(2.0 * np.pi)
        - 0.5 * logdet
    )


class FrozenPhaseGaussianMixture(nn.Module):
    """Positive, immutable full-covariance Gaussian decoder.

    ``forward`` accepts either ``model(z)`` or ``model(mach, z)`` so the same
    object works with the single-state and conditional evaluation utilities.
    """

    def __init__(self, components: GaussianComponents, kernel_chunk: int = 256) -> None:
        super().__init__()
        inverse = np.linalg.inv(components.covariances)
        self.means = nn.Parameter(torch.from_numpy(components.means).float(), requires_grad=False)
        self.register_buffer("inverse_covariances", torch.from_numpy(inverse).float())
        self.register_buffer("log_peaks", torch.from_numpy(_components_to_log_peaks(components)).float())
        self.kernel_chunk = max(1, int(kernel_chunk))
        self.total_mass = float(components.total_mass)

    def forward(self, mach_or_z: torch.Tensor | float, z: torch.Tensor | None = None) -> torch.Tensor:
        points = mach_or_z if z is None else z
        if not torch.is_tensor(points) or points.ndim != 2:
            raise ValueError("phase points must have shape (B,D)")
        accumulated: torch.Tensor | None = None
        for start in range(0, self.means.shape[0], self.kernel_chunk):
            end = min(self.means.shape[0], start + self.kernel_chunk)
            delta = points[:, None, :] - self.means[None, start:end, :]
            q = torch.einsum(
                "bki,kij,bkj->bk",
                delta,
                self.inverse_covariances[start:end],
                delta,
            )
            block = torch.logsumexp(self.log_peaks[None, start:end] - 0.5 * q, dim=1)
            accumulated = block if accumulated is None else torch.logaddexp(accumulated, block)
        if accumulated is None:
            raise RuntimeError("empty Gaussian mixture")
        return accumulated


def gaussian_w2_cost(
    left: GaussianComponents,
    right: GaussianComponents,
    chunk: int = 16,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Pairwise exact squared W2 cost between Gaussian components.

    The covariance trace term is evaluated in batches with ``eigvalsh``.  For
    N=512 and D=4 this avoids a Python loop over 262,144 matrix square roots.
    """

    if left.dim != right.dim:
        raise ValueError("component dimensions do not match")
    dev = torch.device(device)
    dtype = torch.float64
    mu0 = torch.as_tensor(left.means, dtype=dtype, device=dev)
    mu1 = torch.as_tensor(right.means, dtype=dtype, device=dev)
    cov0 = torch.as_tensor(left.covariances, dtype=dtype, device=dev)
    cov1 = torch.as_tensor(right.covariances, dtype=dtype, device=dev)
    trace1 = torch.diagonal(cov1, dim1=-2, dim2=-1).sum(-1)
    output = torch.empty((left.count, right.count), dtype=dtype, device="cpu")
    for start in range(0, left.count, max(1, int(chunk))):
        end = min(left.count, start + max(1, int(chunk)))
        block_cov = cov0[start:end]
        values, vectors = torch.linalg.eigh(0.5 * (block_cov + block_cov.transpose(-1, -2)))
        values = values.clamp_min(1.0e-12).sqrt()
        roots = (vectors * values.unsqueeze(-2)) @ vectors.transpose(-1, -2)
        middle = roots[:, None] @ cov1[None, :] @ roots[:, None]
        eig_middle = torch.linalg.eigvalsh(0.5 * (middle + middle.transpose(-1, -2)))
        trace_root = eig_middle.clamp_min(0.0).sqrt().sum(-1)
        trace0 = torch.diagonal(block_cov, dim1=-2, dim2=-1).sum(-1)[:, None]
        covariance_cost = (trace0 + trace1[None, :] - 2.0 * trace_root).clamp_min(0.0)
        mean_cost = torch.sum((mu0[start:end, None, :] - mu1[None, :, :]) ** 2, dim=-1)
        output[start:end] = (mean_cost + covariance_cost).detach().cpu()
    return output.numpy()


def sinkhorn_plan(
    source_mass: np.ndarray,
    target_mass: np.ndarray,
    cost: np.ndarray,
    epsilon: float = 0.05,
    max_iter: int = 500,
    tolerance: float = 1.0e-8,
) -> tuple[np.ndarray, dict]:
    """Balanced entropic transport plan with stable positive matrix scaling."""

    a = np.maximum(np.asarray(source_mass, dtype=np.float64), 0.0)
    b = np.maximum(np.asarray(target_mass, dtype=np.float64), 0.0)
    a /= np.maximum(a.sum(), _TINY)
    b /= np.maximum(b.sum(), _TINY)
    c = np.asarray(cost, dtype=np.float64)
    if c.shape != (len(a), len(b)) or not np.all(np.isfinite(c)):
        raise ValueError("cost shape/finiteness does not match masses")
    positive = c[c > 0.0]
    scale = float(np.median(positive)) if positive.size else 1.0
    regularization = max(float(epsilon) * scale, 1.0e-12)
    kernel = np.exp(-np.minimum(c / regularization, 700.0))
    kernel = np.maximum(kernel, 1.0e-300)
    u = np.ones_like(a)
    v = np.ones_like(b)
    residual = np.inf
    iteration = 0
    for iteration in range(1, int(max_iter) + 1):
        u = a / np.maximum(kernel @ v, _TINY)
        v = b / np.maximum(kernel.T @ u, _TINY)
        if iteration == 1 or iteration % 10 == 0:
            plan = (u[:, None] * kernel) * v[None, :]
            residual = max(
                float(np.max(np.abs(plan.sum(axis=1) - a))),
                float(np.max(np.abs(plan.sum(axis=0) - b))),
            )
            if residual <= tolerance:
                break
    plan = (u[:, None] * kernel) * v[None, :]
    # A few iterative-proportional-fitting sweeps remove accumulated floating
    # point marginal drift without changing the support of the plan.
    for _ in range(5):
        plan *= (a / np.maximum(plan.sum(axis=1), _TINY))[:, None]
        plan *= (b / np.maximum(plan.sum(axis=0), _TINY))[None, :]
    residual = max(
        float(np.max(np.abs(plan.sum(axis=1) - a))),
        float(np.max(np.abs(plan.sum(axis=0) - b))),
    )
    return plan, {
        "iterations": int(iteration),
        "marginal_residual": residual,
        "epsilon": float(epsilon),
        "cost_scale": scale,
        "regularization": regularization,
    }


def _bures_geodesic(cov0: np.ndarray, cov1: np.ndarray, fraction: float) -> np.ndarray:
    t = float(fraction)
    root0 = _matrix_sqrt(cov0)
    inv_root0 = _matrix_sqrt(cov0, inverse=True)
    middle = root0 @ cov1 @ root0
    transport = inv_root0 @ _matrix_sqrt(middle) @ inv_root0
    affine = (1.0 - t) * np.eye(cov0.shape[0]) + t * transport
    result = affine @ cov0 @ affine.T
    return _symmetric(result) + 1.0e-12 * np.eye(cov0.shape[0])


def _selected_transport_pairs(plan: np.ndarray, max_components: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat = np.asarray(plan, dtype=np.float64).ravel()
    count = max(1, min(int(max_components), int(np.count_nonzero(flat > 0.0))))
    if count >= flat.size:
        selected = np.arange(flat.size)
    else:
        selected = np.argpartition(flat, -count)[-count:]
    weights = flat[selected]
    order = np.argsort(weights)[::-1]
    selected, weights = selected[order], weights[order]
    rows, cols = np.unravel_index(selected, plan.shape)
    weights /= np.maximum(weights.sum(), _TINY)
    return rows, cols, weights


def transport_sparsification_audit(plan: np.ndarray, max_components: int) -> dict:
    """Report how much soft-plan mass survives a compact top-pair decoder."""

    plan_array = np.maximum(np.asarray(plan, dtype=np.float64), 0.0)
    rows, cols, _ = _selected_transport_pairs(plan_array, max_components)
    total = max(float(plan_array.sum()), _TINY)
    probabilities = plan_array.ravel() / total
    positive = probabilities[probabilities > 0.0]
    entropy = -float(np.sum(positive * np.log(positive)))
    return {
        "available_pair_count": int(np.count_nonzero(plan_array > 0.0)),
        "retained_pair_count": int(len(rows)),
        "retained_plan_mass_fraction": float(plan_array[rows, cols].sum() / total),
        "effective_pair_count": float(np.exp(entropy)),
    }


def wasserstein_interpolant(
    left: GaussianComponents,
    right: GaussianComponents,
    fraction: float,
    plan: np.ndarray,
    max_components: int | None = None,
) -> GaussianComponents:
    """Sparse GMM displacement interpolant induced by a component OT plan."""

    t = float(fraction)
    if not 0.0 <= t <= 1.0:
        raise ValueError("fraction must lie in [0,1]")
    rows, cols, probabilities = _selected_transport_pairs(
        plan,
        max_components or max(left.count, right.count),
    )
    means = (1.0 - t) * left.means[rows] + t * right.means[cols]
    covariances = np.stack(
        [_bures_geodesic(left.covariances[i], right.covariances[j], t) for i, j in zip(rows, cols)]
    )
    total_mass = float(np.exp((1.0 - t) * np.log(left.total_mass) + t * np.log(right.total_mass)))
    masses = total_mass * probabilities
    return GaussianComponents(means, covariances, masses, total_mass)


def greedy_correspondence(plan: np.ndarray, cost: np.ndarray | None = None) -> np.ndarray:
    """One-to-one target permutation obtained from a soft transport plan."""

    plan = np.asarray(plan, dtype=np.float64)
    if plan.shape[0] != plan.shape[1]:
        raise ValueError("greedy correspondence requires equal component counts")
    count = plan.shape[0]
    permutation = np.full(count, -1, dtype=np.int64)
    used = np.zeros(count, dtype=bool)
    order = np.argsort(plan.ravel())[::-1]
    for flat in order:
        i, j = divmod(int(flat), count)
        if permutation[i] < 0 and not used[j]:
            permutation[i] = j
            used[j] = True
        if np.all(permutation >= 0):
            break
    if np.any(permutation < 0):
        remaining_rows = np.flatnonzero(permutation < 0)
        remaining_cols = np.flatnonzero(~used)
        metric = -plan if cost is None else np.asarray(cost, dtype=np.float64)
        for i in remaining_rows:
            local = remaining_cols[np.argmin(metric[i, remaining_cols])]
            permutation[i] = local
            remaining_cols = remaining_cols[remaining_cols != local]
    return permutation


def gaussian_rbf_weights(
    query: float,
    anchors: Sequence[float],
    length_scale: float,
    range_guard: bool = True,
) -> np.ndarray:
    anchors_array = np.asarray(anchors, dtype=np.float64)
    if anchors_array.ndim != 1 or anchors_array.size < 1:
        raise ValueError("anchors must be a non-empty vector")
    if range_guard and not float(anchors_array.min()) <= float(query) <= float(anchors_array.max()):
        raise ValueError("query lies outside the fitted Mach interval")
    ell = max(float(length_scale), 1.0e-12)
    logits = -0.5 * ((float(query) - anchors_array) / ell) ** 2
    logits -= logits.max()
    weights = np.exp(logits)
    return weights / weights.sum()


def rbf_euclidean_interpolant(
    query: float,
    anchors: Sequence[float],
    component_sets: Sequence[GaussianComponents],
    transport_plans_to_reference: Sequence[np.ndarray],
    length_scale: float,
) -> GaussianComponents:
    """Local RBF baseline after one-to-one OT component registration.

    This is deliberately a baseline, not a Wasserstein interpolant: registered
    means/covariances are averaged in Euclidean coordinates.
    """

    if not (len(anchors) == len(component_sets) == len(transport_plans_to_reference)):
        raise ValueError("anchors, components, and plans must have equal length")
    reference = component_sets[0]
    weights = gaussian_rbf_weights(query, anchors, length_scale, range_guard=True)
    aligned_means = []
    aligned_covariances = []
    aligned_log_masses = []
    for components, plan in zip(component_sets, transport_plans_to_reference):
        if components.count != reference.count:
            raise ValueError("RBF baseline requires a common component count")
        permutation = greedy_correspondence(plan)
        aligned_means.append(components.means[permutation])
        aligned_covariances.append(components.covariances[permutation])
        aligned_log_masses.append(np.log(np.maximum(components.masses[permutation], _TINY)))
    means = np.tensordot(weights, np.stack(aligned_means), axes=(0, 0))
    covariances = np.tensordot(weights, np.stack(aligned_covariances), axes=(0, 0))
    covariances = _symmetric(covariances) + 1.0e-12 * np.eye(reference.dim)[None, :, :]
    log_masses = np.tensordot(weights, np.stack(aligned_log_masses), axes=(0, 0))
    masses = np.exp(log_masses - np.max(log_masses))
    total_mass = float(
        np.exp(np.dot(weights, np.log([max(item.total_mass, _TINY) for item in component_sets])))
    )
    masses *= total_mass / masses.sum()
    return GaussianComponents(means, covariances, masses, total_mass)


def project_discrete_rho_u_temperature(
    distribution: np.ndarray,
    velocities: np.ndarray,
    quadrature_weights: np.ndarray,
    target_rho: float,
    target_ux: float,
    target_temperature: float,
    max_iter: int = 30,
    tolerance: float = 1.0e-8,
) -> tuple[np.ndarray, dict]:
    """Positive exponential tilt matching discrete rho, ux, and T.

    Shape parameters solve for the expected streamwise velocity and raw
    energy; a final positive scale enforces density.  The operation never uses
    the held-out distribution unless the caller incorrectly supplies held-out
    targets, which the pipeline forbids.
    """

    f = np.maximum(np.asarray(distribution, dtype=np.float64), 1.0e-300)
    velocity = np.asarray(velocities, dtype=np.float64)
    weights = np.asarray(quadrature_weights, dtype=np.float64)
    rho_target = max(float(target_rho), 1.0e-30)
    temperature_target = max(float(target_temperature), 1.0e-10)
    ux_target = float(target_ux)
    v2 = np.sum(velocity * velocity, axis=1)
    energy_target = ux_target * ux_target + 3.0 * temperature_target
    scale_u = max(np.sqrt(temperature_target), 1.0e-6)
    scale_e = max(energy_target, temperature_target, 1.0e-6)
    features = np.column_stack(
        [
            (velocity[:, 0] - ux_target) / scale_u,
            (v2 - energy_target) / scale_e,
        ]
    )
    log_base = np.log(f)
    parameters = np.zeros(2, dtype=np.float64)

    def state(candidate: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        logits = log_base + features @ candidate
        logits -= float(np.max(logits))
        mass = np.exp(np.clip(logits, -745.0, 0.0)) * weights
        total = max(float(mass.sum()), _TINY)
        probabilities = mass / total
        residual = probabilities @ features
        centered = features - residual[None, :]
        jacobian = (centered * probabilities[:, None]).T @ centered
        norm = float(np.linalg.norm(residual))
        return probabilities, residual, jacobian, norm

    converged = False
    iteration = 0
    for iteration in range(1, int(max_iter) + 1):
        _, residual, jacobian, norm = state(parameters)
        if norm <= tolerance:
            converged = True
            break
        try:
            step = np.linalg.solve(jacobian + 1.0e-10 * np.eye(2), residual)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(jacobian + 1.0e-8 * np.eye(2), residual, rcond=None)[0]
        accepted = False
        factor = 1.0
        for _ in range(16):
            candidate = parameters - factor * step
            if state(candidate)[3] < norm:
                parameters = candidate
                accepted = True
                break
            factor *= 0.5
        if not accepted:
            break

    logits = log_base + features @ parameters
    logits -= float(np.max(logits))
    shape = np.exp(np.clip(logits, -745.0, 0.0))
    projected = shape * (rho_target / max(float(np.sum(shape * weights)), _TINY))
    fw = projected * weights
    rho = float(fw.sum())
    ux = float(np.sum(fw * velocity[:, 0]) / max(rho, _TINY))
    raw_energy = float(np.sum(fw * v2) / max(rho, _TINY))
    temperature = (raw_energy - ux * ux) / 3.0
    relative_residual = max(
        abs(rho - rho_target) / rho_target,
        abs(ux - ux_target) / max(abs(ux_target), scale_u),
        abs(temperature - temperature_target) / temperature_target,
    )
    return projected, {
        "converged": bool(converged or relative_residual <= 10.0 * tolerance),
        "iterations": int(iteration),
        "relative_residual": float(relative_residual),
        "rho": rho,
        "ux": ux,
        "T": float(temperature),
    }


def interpolate_training_profiles(
    query_mach: float,
    query_x_normalized: np.ndarray,
    training_machs: Sequence[float],
    training_profiles: Sequence[dict[str, np.ndarray]],
    length_scale: float,
    keys: Iterable[str] = ("rho", "ux", "T"),
) -> dict[str, np.ndarray]:
    """RBF-interpolate profiles that were extracted from training cases only."""

    if len(training_machs) != len(training_profiles):
        raise ValueError("training Mach values and profiles must have equal length")
    weights = gaussian_rbf_weights(query_mach, training_machs, length_scale, range_guard=True)
    query_x = np.asarray(query_x_normalized, dtype=np.float64)
    output: dict[str, np.ndarray] = {}
    for key in keys:
        aligned = []
        for profile in training_profiles:
            x = np.asarray(profile["x_normalized"], dtype=np.float64)
            values = np.asarray(profile[key], dtype=np.float64)
            aligned.append(np.interp(query_x, x, values, left=values[0], right=values[-1]))
        output[key] = np.tensordot(weights, np.stack(aligned), axes=(0, 0))
    output["rho"] = np.maximum(output["rho"], 1.0e-12)
    output["T"] = np.maximum(output["T"], 1.0e-10)
    output["rbf_weights"] = weights
    return output
