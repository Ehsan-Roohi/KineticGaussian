#!/usr/bin/env python3
from __future__ import annotations

"""Run the five-stage MCWGO leave-one-Mach-out experiment.

Stages
------
1. Fit one positive phase-space Gaussian mixture to every training Mach.
2. Register Gaussian atoms with balanced GMM optimal transport.
3. Withhold one complete interior Mach state from every fit and profile guide.
4. Compare legacy polynomial conditioning, registered Gaussian-RBF averaging,
   GMM Wasserstein displacement interpolation, and the moment-projected hybrid.
5. Recompute distribution and transport/high-order moment errors with the
   held-out DVM quadrature and emit JSON/CSV artifacts.

No new DVM calculation is performed.  The held-out distribution and moments
are opened only after all fit/interpolation objects and training-only moment
targets have been constructed.
"""

import argparse
import csv
import gc
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from kgfr.conditional_models import ConditionalPhaseGaussianMixture
from kgfr.data import CoordinateNormalizer, ShockFullState
from kgfr.mcwgo import (
    FrozenPhaseGaussianMixture,
    GaussianComponents,
    gaussian_w2_cost,
    interpolate_training_profiles,
    phase_model_to_components,
    rbf_euclidean_interpolant,
    sinkhorn_plan,
    transport_sparsification_audit,
    wasserstein_interpolant,
)
from kgfr.mcwgo_evaluation import (
    FixedMachConditionalDecoder,
    evaluate_decoder,
    extract_training_profile,
)
from kgfr.models import PhaseGaussianMixture, optimizer_for_model
from kgfr.moments import moment_loss_sampled
from kgfr.parametric_data import ShockCaseSpec, load_case_manifest
from kgfr.utils import choose_device, load_json, set_seed


REPO = Path(__file__).resolve().parent


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n", encoding="utf-8")


def _save_components(path: Path, components: GaussianComponents) -> None:
    """Save an interpolated decoder in an implementation-independent format."""

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        means=components.means,
        covariances=components.covariances,
        masses=components.masses,
        total_mass=np.asarray(components.total_mass, dtype=np.float64),
    )


def _component_fingerprint(components: GaussianComponents) -> str:
    digest = hashlib.sha256()
    for array in (components.means, components.covariances, components.masses):
        digest.update(np.ascontiguousarray(array, dtype=np.float64).tobytes())
    digest.update(np.asarray(components.total_mass, dtype=np.float64).tobytes())
    return digest.hexdigest()


def _transport_plan(
    left: GaussianComponents,
    right: GaussianComponents,
    cache: Path,
    cfg: dict,
    device: str,
) -> tuple[np.ndarray, dict]:
    """Load a provenance-matched plan or compute and cache a new one."""

    left_fingerprint = _component_fingerprint(left)
    right_fingerprint = _component_fingerprint(right)
    reuse = cache.exists() and bool(cfg.get("reuse_plans", True))
    if reuse:
        with np.load(cache, allow_pickle=True) as archive:
            plan = np.asarray(archive["plan"], dtype=np.float64)
            status = json.loads(str(archive["status"].item()))
            cached_left = str(archive["left_fingerprint"].item()) if "left_fingerprint" in archive else ""
            cached_right = str(archive["right_fingerprint"].item()) if "right_fingerprint" in archive else ""
        valid = (
            plan.shape == (left.count, right.count)
            and cached_left == left_fingerprint
            and cached_right == right_fingerprint
            and math.isclose(float(status.get("epsilon", math.nan)), float(cfg.get("epsilon", 0.05)))
        )
        if valid:
            return plan, status
        raise RuntimeError(
            f"stale transport cache {cache}; use a new output directory or set reuse_plans=false"
        )

    cost = gaussian_w2_cost(
        left,
        right,
        chunk=int(cfg.get("cost_chunk", 16)),
        device=device,
    )
    plan, status = sinkhorn_plan(
        left.probabilities,
        right.probabilities,
        cost,
        epsilon=float(cfg.get("epsilon", 0.05)),
        max_iter=int(cfg.get("max_iter", 500)),
        tolerance=float(cfg.get("tolerance", 1.0e-8)),
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        plan=plan,
        status=json.dumps(status),
        left_fingerprint=left_fingerprint,
        right_fingerprint=right_fingerprint,
    )
    return plan, status


def _logf_loss(prediction: torch.Tensor, target: torch.Tensor, weights: torch.Tensor, cfg: dict) -> torch.Tensor:
    error = torch.clamp(
        prediction - target,
        -float(cfg.get("logf_error_clip", 30.0)),
        float(cfg.get("logf_error_clip", 30.0)),
    )
    if str(cfg.get("logf_loss", "huber")) == "huber":
        absolute = torch.abs(error)
        pointwise = torch.where(absolute < 1.0, 0.5 * error * error, absolute - 0.5)
    else:
        pointwise = error * error
    return torch.mean(weights * pointwise)


def _normalizer_from_training_specs(specs: Sequence[ShockCaseSpec]) -> CoordinateNormalizer:
    z_min: np.ndarray | None = None
    z_max: np.ndarray | None = None
    for spec in specs:
        with np.load(spec.data_path, allow_pickle=True) as archive:
            x = np.asarray(archive["x"], dtype=np.float64)
            velocity = np.asarray(archive["v"], dtype=np.float64)
        local_min = np.array([x.min(), *velocity.min(axis=0)], dtype=np.float32)
        local_max = np.array([x.max(), *velocity.max(axis=0)], dtype=np.float32)
        z_min = local_min if z_min is None else np.minimum(z_min, local_min)
        z_max = local_max if z_max is None else np.maximum(z_max, local_max)
    if z_min is None or z_max is None:
        raise ValueError("no training cases were supplied")
    return CoordinateNormalizer.from_bounds(z_min, z_max)


@torch.no_grad()
def _single_probe(
    model: PhaseGaussianMixture,
    data: ShockFullState,
    sampling: dict,
    training: dict,
    seed: int,
    device: torch.device,
) -> float:
    state = np.random.get_state()
    np.random.seed(seed)
    was_training = model.training
    model.eval()
    try:
        z, target, weights = data.sample_phase_batch(
            x_batch=int(sampling.get("probe_x_batch", 12)),
            vel_per_x=int(sampling.get("probe_vel_per_x", 256)),
            uniform_vel_frac=float(sampling.get("uniform_vel_frac", 0.15)),
            mass_alpha=float(sampling.get("mass_alpha", 0.55)),
            device=device,
        )
        return float(_logf_loss(model(z), target, weights, training).cpu())
    finally:
        np.random.set_state(state)
        model.train(was_training)


def _single_model_from_cfg(cfg: dict) -> PhaseGaussianMixture:
    model_cfg = cfg.get("model", {})
    return PhaseGaussianMixture(
        num_kernels=int(model_cfg.get("num_kernels", 512)),
        variant=str(model_cfg.get("variant", "xvx")),
        log_scale_min=float(model_cfg.get("log_scale_min", -6.0)),
        log_scale_max=float(model_cfg.get("log_scale_max", -0.7)),
        init_log_scale=float(model_cfg.get("init_log_scale", -2.4)),
        init_log_amp=float(model_cfg.get("init_log_amp", -7.0)),
    )


def _fit_single_case(
    spec: ShockCaseSpec,
    normalizer: CoordinateNormalizer,
    cfg: dict,
    output: Path,
    device: torch.device,
    seed: int,
) -> tuple[GaussianComponents, dict[str, np.ndarray]]:
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "best.pt"
    data = ShockFullState(
        spec.data_path,
        moment_path=spec.moment_path,
        f_floor=float(cfg.get("sampling", {}).get("f_floor", 1.0e-35)),
        normalizer=normalizer,
    )
    profile = extract_training_profile(data)
    model = _single_model_from_cfg(cfg).to(device)

    if checkpoint_path.exists() and bool(cfg.get("reuse_checkpoints", True)):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if checkpoint.get("coord_normalizer") != normalizer.state_dict():
            raise RuntimeError(f"cached normalizer mismatch in {checkpoint_path}")
        if checkpoint.get("fit_config") != cfg:
            raise RuntimeError(
                f"cached fit config mismatch in {checkpoint_path}; use a new output directory "
                "or set reuse_checkpoints=false"
            )
        model.load_state_dict(checkpoint["model_state"])
        print(f"[mcwgo] reuse {spec.name}: {checkpoint_path}", flush=True)
        components = phase_model_to_components(model)
        del data, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return components, profile

    set_seed(seed)
    model_cfg = cfg.get("model", {})
    init_count = int(model_cfg.get("init_samples", max(10000, 20 * model.num_kernels)))
    model.initialize_centers_from_samples(data.sample_init_points(init_count, device=device))
    training = cfg.get("train", {})
    sampling = cfg.get("sampling", {})
    optimizer = optimizer_for_model(model, training)
    steps = int(training.get("steps", 80000))
    eval_every = max(1, int(training.get("eval_every", 1000)))
    log_every = max(1, int(training.get("log_every", 100)))
    lambda_moment = float(training.get("lambda_moment", 0.0))
    moment_every = max(1, int(training.get("moment_every", 10)))
    moment_keys = list(training.get("moment_keys", ["rho", "ux", "T", "qx", "sig", "M300"]))
    best_probe = math.inf
    history: list[dict] = []
    started = time.time()
    for step in range(1, steps + 1):
        model.train()
        z, target, weights = data.sample_phase_batch(
            x_batch=int(sampling.get("x_batch", 24)),
            vel_per_x=int(sampling.get("vel_per_x", 384)),
            uniform_vel_frac=float(sampling.get("uniform_vel_frac", 0.15)),
            mass_alpha=float(sampling.get("mass_alpha", 0.55)),
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        loss_logf = _logf_loss(model(z), target, weights, training)
        loss_moment = torch.zeros((), device=device)
        if lambda_moment > 0.0 and step % moment_every == 0:
            indices = torch.from_numpy(data.sample_x_indices(int(training.get("moment_x_count", 12)))).to(
                device=device, dtype=torch.long
            )
            loss_moment, _ = moment_loss_sampled(
                model,
                data,
                indices,
                moment_keys,
                vel_count=int(training.get("moment_vel_count", 1536)),
                uniform_frac=float(training.get("moment_uniform_vel_frac", 0.10)),
                mass_alpha=float(training.get("moment_mass_alpha", 0.55)),
            )
        loss = loss_logf + lambda_moment * loss_moment
        loss.backward()
        grad_clip = float(training.get("grad_clip", 1.0))
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        probe = math.nan
        if step == 1 or step % eval_every == 0 or step == steps:
            probe = _single_probe(model, data, sampling, training, seed + 104729, device)
            if probe < best_probe:
                best_probe = probe
                torch.save(
                    {
                        "step": step,
                        "best_probe": best_probe,
                        "model_state": model.state_dict(),
                        "model_meta": model.metadata(),
                        "coord_normalizer": normalizer.state_dict(),
                        "case": spec.state_dict(),
                        "fit_config": cfg,
                    },
                    checkpoint_path,
                )
        if step == 1 or step % log_every == 0 or step == steps:
            row = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "logf": float(loss_logf.detach().cpu()),
                "moment": float(loss_moment.detach().cpu()),
                "probe": probe,
                "seconds": time.time() - started,
            }
            history.append(row)
            print(f"[mcwgo] fit {spec.name} {row}", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    _write_json(output / "history.json", {"case": spec.state_dict(), "rows": history})
    components = phase_model_to_components(model)
    del data, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return components, profile


def _conditional_model_from_cfg(cfg: dict) -> ConditionalPhaseGaussianMixture:
    model_cfg = cfg.get("model", {})
    return ConditionalPhaseGaussianMixture(
        num_kernels=int(model_cfg.get("num_kernels", 512)),
        variant=str(model_cfg.get("variant", "xvx")),
        mach_degree=int(model_cfg.get("mach_degree", 2)),
        conditioning=str(model_cfg.get("conditioning", "all")),
        log_scale_min=float(model_cfg.get("log_scale_min", -6.0)),
        log_scale_max=float(model_cfg.get("log_scale_max", -0.7)),
        init_log_scale=float(model_cfg.get("init_log_scale", -2.4)),
        init_log_amp=float(model_cfg.get("init_log_amp", -7.0)),
    )


def _legacy_decoder(
    pipeline_cfg: dict,
    train_specs: Sequence[ShockCaseSpec],
    holdout: ShockCaseSpec,
    manifest_path: Path,
    fold_dir: Path,
    device: torch.device,
) -> tuple[nn.Module | None, dict]:
    legacy = pipeline_cfg.get("legacy_polynomial", {})
    if not bool(legacy.get("enabled", True)):
        return None, {"enabled": False}
    run_name = f"legacy_without_{holdout.name}"
    legacy_dir = fold_dir / "legacy" / run_name
    checkpoint_path = legacy_dir / "best.pt"
    train_machs = [item.mach for item in train_specs]
    config = {
        "run_name": run_name,
        "manifest_path": str(manifest_path),
        "output_dir": str(fold_dir / "legacy"),
        "device": str(device),
        "seed": int(pipeline_cfg.get("seed", 1234)),
        "mach_bounds": [min(train_machs), max(train_machs)],
        "train_cases": [item.name for item in train_specs],
        "holdout_cases": [holdout.name],
        "eval_cases": [holdout.name],
        "data": {"coordinate_normalization": "shared_training"},
        "model": legacy.get(
            "model",
            {
                "variant": "xvx",
                "mach_degree": 3,
                "conditioning": "all",
                "num_kernels": 512,
            },
        ),
        "sampling": legacy.get("sampling", pipeline_cfg.get("single_fit", {}).get("sampling", {})),
        "train": legacy.get("train", pipeline_cfg.get("single_fit", {}).get("train", {})),
        "evaluation": {"moment_keys": pipeline_cfg.get("evaluation", {}).get("moment_keys", [])},
    }
    config_path = fold_dir / "legacy" / "config.json"
    _write_json(config_path, config)
    reuse_legacy = checkpoint_path.exists() and bool(legacy.get("reuse_checkpoint", True))
    if reuse_legacy:
        cached = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if cached.get("config") != config:
            raise RuntimeError(
                f"cached legacy config mismatch in {checkpoint_path}; use a new output directory "
                "or set legacy_polynomial.reuse_checkpoint=false"
            )
    else:
        subprocess.run(
            [sys.executable, str(REPO / "train_conditional_shocks.py"), "--config", str(config_path)],
            cwd=REPO,
            check=True,
        )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = _conditional_model_from_cfg(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    bounds = checkpoint["coordinate_state"]["mach_bounds"]
    normalized_mach = (holdout.mach - 0.5 * (bounds[0] + bounds[1])) / (0.5 * (bounds[1] - bounds[0]))
    return FixedMachConditionalDecoder(model, normalized_mach), {
        "enabled": True,
        "checkpoint": str(checkpoint_path),
        "normalized_mach": normalized_mach,
        "parameter_count": model.parameter_count(),
    }


def _write_profile_csv(path: Path, evaluation: dict) -> None:
    prediction = evaluation["prediction"]
    reference = evaluation["reference"]
    keys = [key for key in prediction if key in reference]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", *[f"{key}_pred" for key in keys], *[f"{key}_ref" for key in keys]])
        writer.writerows(
            zip(
                evaluation["x"],
                *[prediction[key] for key in keys],
                *[reference[key] for key in keys],
            )
        )


def _compact_metrics(evaluation: dict) -> dict:
    return {
        "phase_relative_l2": evaluation["phase_relative_l2"],
        "phase_quadrature_relative_l2": evaluation["phase_quadrature_relative_l2"],
        "moment_relative_l2": evaluation["moment_relative_l2"],
        "evaluated_x_count": evaluation["evaluated_x_count"],
        "projection": evaluation["projection"],
    }


def _component_storage(components: GaussianComponents) -> dict:
    independent_covariance = components.dim * (components.dim + 1) // 2
    values = components.count * (components.dim + independent_covariance + 1)
    return {
        "component_count": components.count,
        "independent_float_values": int(values),
        "float32_bytes": int(4 * values),
    }


def _select_holdout(specs: Sequence[ShockCaseSpec], cfg: dict, name: str | None, index: int | None) -> ShockCaseSpec:
    configured = list(cfg.get("holdout_cases", []))
    if not configured:
        ordered = sorted(specs, key=lambda item: item.mach)
        configured = [item.name for item in ordered[1:-1]]
    if name is None:
        if index is None:
            if len(configured) != 1:
                raise ValueError("provide --holdout or --holdout-index when multiple holdouts are configured")
            name = configured[0]
        else:
            name = configured[int(index)]
    selected = next((item for item in specs if item.name == name), None)
    if selected is None:
        raise KeyError(f"unknown holdout {name!r}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Five-stage MCWGO leave-one-Mach-out pipeline")
    parser.add_argument("--config", required=True)
    parser.add_argument("--holdout", default=None)
    parser.add_argument("--holdout-index", type=int, default=None)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = load_json(config_path)
    set_seed(int(cfg.get("seed", 1234)))
    device = choose_device(cfg.get("device", "cuda"))
    manifest_path = Path(cfg["manifest_path"]).resolve()
    specs, _ = load_case_manifest(manifest_path)
    holdout = _select_holdout(specs, cfg, args.holdout, args.holdout_index)
    train_specs = sorted([item for item in specs if item.name != holdout.name], key=lambda item: item.mach)
    if not (train_specs[0].mach < holdout.mach < train_specs[-1].mach):
        raise ValueError("MCWGO interpolation audit accepts interior holdouts only; endpoint queries are extrapolation")

    fold_dir = Path(cfg.get("output_dir", "runs/mcwgo")) / f"holdout_{holdout.name}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    _write_json(fold_dir / "config.resolved.json", cfg)
    normalizer = _normalizer_from_training_specs(train_specs)
    _write_json(
        fold_dir / "split.json",
        {
            "holdout": holdout.state_dict(),
            "training": [item.state_dict() for item in train_specs],
            "normalizer_source": "training coordinate domains only",
            "normalizer": normalizer.state_dict(),
        },
    )

    # Stage 1: independent positive Gaussian fits.
    components: list[GaussianComponents] = []
    training_profiles: list[dict[str, np.ndarray]] = []
    fit_cfg = cfg.get("single_fit", {})
    for position, spec in enumerate(train_specs):
        fitted, profile = _fit_single_case(
            spec,
            normalizer,
            fit_cfg,
            fold_dir / "stage1_individual_fits" / spec.name,
            device,
            seed=int(cfg.get("seed", 1234)) + 1009 * position,
        )
        components.append(fitted)
        training_profiles.append(profile)

    # Stage 2: component OT.  Pair plans are cached because exact Gaussian W2
    # costs dominate setup time at N=512.
    ot_cfg = cfg.get("optimal_transport", {})
    cost_device = str(ot_cfg.get("cost_device", "cuda" if torch.cuda.is_available() else "cpu"))
    reference_position = int(np.argmin([abs(item.mach - holdout.mach) for item in train_specs]))
    ordered_positions = [reference_position] + [i for i in range(len(train_specs)) if i != reference_position]
    rbf_specs = [train_specs[i] for i in ordered_positions]
    rbf_components = [components[i] for i in ordered_positions]
    plans_to_reference: list[np.ndarray] = []
    identity = np.diag(rbf_components[0].probabilities)
    plans_to_reference.append(identity)
    ot_audit: dict[str, dict] = {}
    for local_index in range(1, len(rbf_components)):
        target_spec = rbf_specs[local_index]
        cache = fold_dir / "stage2_transport" / f"{rbf_specs[0].name}_to_{target_spec.name}.npz"
        plan, status = _transport_plan(
            rbf_components[0],
            rbf_components[local_index],
            cache,
            ot_cfg,
            cost_device,
        )
        plans_to_reference.append(plan)
        ot_audit[f"{rbf_specs[0].name}->{target_spec.name}"] = status

    left_position = max(i for i, item in enumerate(train_specs) if item.mach < holdout.mach)
    right_position = min(i for i, item in enumerate(train_specs) if item.mach > holdout.mach)
    left_spec, right_spec = train_specs[left_position], train_specs[right_position]
    left_components, right_components = components[left_position], components[right_position]
    bracket_cache = fold_dir / "stage2_transport" / f"{left_spec.name}_to_{right_spec.name}.npz"
    bracket_plan, bracket_status = _transport_plan(
        left_components,
        right_components,
        bracket_cache,
        ot_cfg,
        cost_device,
    )
    ot_audit[f"{left_spec.name}->{right_spec.name}"] = bracket_status
    _write_json(fold_dir / "stage2_transport" / "audit.json", ot_audit)

    # Stage 3: freeze and record the leave-one-Mach-out split.  Paths are
    # metadata; the held-out full-state archive is not opened in stages 1--4.
    _write_json(
        fold_dir / "stage3_leave_one_out" / "audit.json",
        {
            "query": {"name": holdout.name, "mach": holdout.mach},
            "training_cases": [item.state_dict() for item in train_specs],
            "interior_query": True,
            "heldout_distribution_opened_during_stages_1_to_4": False,
            "coordinate_normalizer_source": "training coordinate domains only",
        },
    )

    # Stage 4: construct every held-out decoder without opening held-out f.
    rbf_length = float(cfg.get("rbf", {}).get("length_scale", np.median(np.diff([x.mach for x in train_specs]))))
    rbf_atoms = rbf_euclidean_interpolant(
        holdout.mach,
        [item.mach for item in rbf_specs],
        rbf_components,
        plans_to_reference,
        length_scale=rbf_length,
    )
    fraction = (holdout.mach - left_spec.mach) / (right_spec.mach - left_spec.mach)
    retained_components = int(ot_cfg.get("max_components", left_components.count))
    ot_atoms = wasserstein_interpolant(
        left_components,
        right_components,
        fraction,
        bracket_plan,
        max_components=retained_components,
    )
    rbf_decoder = FrozenPhaseGaussianMixture(rbf_atoms, kernel_chunk=int(cfg.get("evaluation", {}).get("kernel_chunk", 256))).to(device)
    ot_decoder = FrozenPhaseGaussianMixture(ot_atoms, kernel_chunk=int(cfg.get("evaluation", {}).get("kernel_chunk", 256))).to(device)

    # Training-only low-order targets for the positivity-preserving projection.
    query_x_normalized = np.linspace(-1.0, 1.0, int(cfg.get("moment_projection", {}).get("profile_points", 1025)))
    guide_on_uniform = interpolate_training_profiles(
        holdout.mach,
        query_x_normalized,
        [item.mach for item in train_specs],
        training_profiles,
        length_scale=float(cfg.get("moment_projection", {}).get("length_scale", rbf_length)),
    )

    _save_components(fold_dir / "stage4_decoders" / "rbf_euclidean.npz", rbf_atoms)
    _save_components(fold_dir / "stage4_decoders" / "gmm_wasserstein.npz", ot_atoms)
    np.savez_compressed(
        fold_dir / "stage4_decoders" / "training_only_moment_guide.npz",
        x_normalized=query_x_normalized,
        rho=guide_on_uniform["rho"],
        ux=guide_on_uniform["ux"],
        T=guide_on_uniform["T"],
        rbf_weights=guide_on_uniform["rbf_weights"],
        training_machs=np.asarray([item.mach for item in train_specs], dtype=np.float64),
    )
    _write_json(
        fold_dir / "stage4_decoders" / "metadata.json",
        {
            "rbf_euclidean": _component_storage(rbf_atoms),
            "gmm_wasserstein": _component_storage(ot_atoms),
            "transport_sparsification": transport_sparsification_audit(
                bracket_plan,
                retained_components,
            ),
            "bracket": {
                "left": left_spec.name,
                "right": right_spec.name,
                "fraction": fraction,
            },
            "moment_guide_provenance": "RBF interpolation of rho/ux/T profiles from training cases only",
            "heldout_distribution_opened": False,
        },
    )

    legacy_decoder, legacy_meta = _legacy_decoder(cfg, train_specs, holdout, manifest_path, fold_dir, device)

    # Only now is the held-out distribution loaded.
    heldout_data = ShockFullState(
        holdout.data_path,
        moment_path=holdout.moment_path,
        f_floor=float(fit_cfg.get("sampling", {}).get("f_floor", 1.0e-35)),
        normalizer=normalizer,
    )
    projection_targets = {
        key: np.interp(
            heldout_data.x_norm,
            query_x_normalized,
            guide_on_uniform[key],
            left=guide_on_uniform[key][0],
            right=guide_on_uniform[key][-1],
        )
        for key in ("rho", "ux", "T")
    }
    eval_cfg = cfg.get("evaluation", {})
    keys = list(eval_cfg.get("moment_keys", ["rho", "ux", "T", "qx", "sig", "M300", "M400", "M400neq"]))
    methods: dict[str, tuple[nn.Module, dict[str, np.ndarray] | None, dict]] = {
        "rbf_euclidean": (rbf_decoder, None, _component_storage(rbf_atoms)),
        "gmm_wasserstein": (ot_decoder, None, _component_storage(ot_atoms)),
        "mcwgo_projected": (ot_decoder, projection_targets, _component_storage(ot_atoms)),
    }
    if legacy_decoder is not None:
        methods = {"legacy_polynomial": (legacy_decoder, None, legacy_meta), **methods}

    summary = {
        "experiment": "MCWGO five-stage leave-one-Mach-out audit",
        "holdout": holdout.state_dict(),
        "training_cases": [item.state_dict() for item in train_specs],
        "bracket": {
            "left": left_spec.name,
            "right": right_spec.name,
            "fraction": fraction,
        },
        "rbf_length_scale": rbf_length,
        "projection_target_provenance": "RBF interpolation of rho/ux/T profiles from training cases only",
        "methods": {},
    }
    for method_name, (decoder, targets, method_meta) in methods.items():
        print(f"[mcwgo] evaluate {holdout.name}: {method_name}", flush=True)
        evaluation = evaluate_decoder(
            decoder,
            heldout_data,
            keys=keys,
            x_stride=int(eval_cfg.get("x_stride", 5)),
            velocity_chunk=int(eval_cfg.get("velocity_chunk", 4096)),
            projection_targets=targets,
        )
        _write_profile_csv(fold_dir / "stage5_evaluation" / f"{method_name}_profiles.csv", evaluation)
        summary["methods"][method_name] = {"representation": method_meta, **_compact_metrics(evaluation)}
    _write_json(fold_dir / "stage5_evaluation" / "metrics.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=True), flush=True)
    print(f"[mcwgo] complete: {fold_dir}", flush=True)


if __name__ == "__main__":
    main()
