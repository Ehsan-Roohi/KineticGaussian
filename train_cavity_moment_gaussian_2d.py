#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from kgfr.cavity_data import load_cavity_fields
from kgfr.cavity_model import SharedSupportCavityGaussian, count_trainable_parameters


def relative_l2(predicted: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(predicted - reference) / (np.linalg.norm(reference) + 1.0e-300))


def resolve_path(config_path: Path, raw: str) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    candidates = (Path.cwd() / path, config_path.parent / path, config_path.parent.parent / path)
    return next((item.resolve() for item in candidates if item.exists()), candidates[0].resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the shared-support 20-field cavity Gaussian map")
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default=None, help="Override config device, e.g. cpu or cuda")
    parser.add_argument("--steps", type=int, default=None, help="Override steps for a smoke test")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    seed = int(config.get("seed", 1234))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    requested_device = args.device or config.get("device", "cuda")
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; pass --device cpu for a software smoke test")
    device = torch.device(requested_device)

    keys = tuple(config["keys"])
    data_path = resolve_path(config_path, config["data_path"])
    data = load_cavity_fields(data_path, keys)
    xy_np, values_np = data.flattened()
    value_mean = values_np.mean(axis=0)
    value_scale = values_np.std(axis=0)
    value_scale[value_scale < 1.0e-12] = 1.0
    standardized = (values_np - value_mean) / value_scale

    xy = torch.as_tensor(xy_np, dtype=torch.float32, device=device)
    target = torch.as_tensor(standardized, dtype=torch.float32, device=device)
    model_cfg = config["model"]
    model = SharedSupportCavityGaussian(
        num_kernels=int(model_cfg["num_kernels"]),
        num_fields=len(keys),
        init_log_scale=float(model_cfg["init_log_scale"]),
        seed=seed,
    )
    model.reset_centers(xy.min(dim=0).values.cpu(), xy.max(dim=0).values.cpu(), seed)
    model.to(device)

    expected = int(model_cfg["num_kernels"]) * (4 + len(keys)) + len(keys)
    actual = count_trainable_parameters(model)
    if actual != expected:
        raise RuntimeError(f"Parameter-accounting failure: expected {expected}, found {actual}")

    train_cfg = config["train"]
    steps = int(args.steps if args.steps is not None else train_cfg["steps"])
    batch = min(int(train_cfg["batch"]), xy.shape[0])
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["lr"]))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    log_every = max(1, int(train_cfg.get("log_every", 100)))
    save_every = max(1, int(train_cfg.get("save_every", 2000)))

    output_root = resolve_path(config_path, config.get("output_dir", "runs"))
    run_dir = output_root / config["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    history: list[dict[str, float | int]] = []
    start = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        index = torch.randint(0, xy.shape[0], (batch,), device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = torch.mean((model(xy[index]) - target[index]).square())
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if step == 1 or step % log_every == 0 or step == steps:
            row = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "gradient_norm": float(torch.as_tensor(gradient_norm).detach().cpu()),
                "elapsed_seconds": time.perf_counter() - start,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
        if step % save_every == 0 or step == steps:
            torch.save({"model": model.state_dict(), "step": step}, run_dir / "last.pt")

    with (run_dir / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    model.eval()
    with torch.no_grad():
        prediction_standardized = model(xy).cpu().numpy()
    prediction = prediction_standardized * value_scale + value_mean
    ny, nx = data.shape
    prediction_grid = prediction.reshape(ny, nx, len(keys))
    errors = {key: relative_l2(prediction[:, index], values_np[:, index]) for index, key in enumerate(keys)}
    worst = max(errors, key=errors.get)
    metrics = {
        "run_name": config["run_name"],
        "data_path": str(data_path),
        "grid": [ny, nx],
        "num_kernels": model.num_kernels,
        "parameters": actual,
        "training_seconds": time.perf_counter() - start,
        "max_relative_l2": errors[worst],
        "max_field": worst,
        "relative_l2": errors,
    }
    (run_dir / "cavity_errors.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savez_compressed(
        run_dir / "cavity_predictions.npz",
        x=data.x,
        y=data.y,
        dvm=data.values,
        gaussian=prediction_grid,
        keys=np.asarray(keys),
        value_mean=value_mean,
        value_scale=value_scale,
    )
    torch.save(
        {
            "model": model.state_dict(),
            "config": config,
            "keys": keys,
            "value_mean": value_mean,
            "value_scale": value_scale,
            "metrics": metrics,
        },
        run_dir / "model.pt",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
