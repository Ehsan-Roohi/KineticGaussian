#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from kgfr.cavity_data import load_cavity_fields
from kgfr.cavity_model import SharedSupportCavityGaussian


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained shared-support cavity Gaussian map")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default=None, help="Tecplot BLOCK .dat or cavity NPZ; defaults to checkpoint config")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).resolve()
    payload = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
    config = payload["config"]
    keys = tuple(payload["keys"])
    source = Path(args.data or config["data_path"]).expanduser()
    if not source.is_absolute():
        source = (Path.cwd() / source).resolve()
    data = load_cavity_fields(source, keys)
    xy_np, reference = data.flattened()

    model = SharedSupportCavityGaussian(
        int(config["model"]["num_kernels"]), len(keys), float(config["model"]["init_log_scale"]),
        int(config.get("seed", 1234)),
    ).to(args.device)
    model.load_state_dict(payload["model"])
    model.eval()
    with torch.no_grad():
        normalized = model(torch.as_tensor(xy_np, dtype=torch.float32, device=args.device)).cpu().numpy()
    mean = np.asarray(payload["value_mean"], dtype=np.float64)
    scale = np.asarray(payload["value_scale"], dtype=np.float64)
    predicted = normalized * scale + mean
    errors = {
        key: float(np.linalg.norm(predicted[:, i] - reference[:, i]) / (np.linalg.norm(reference[:, i]) + 1e-300))
        for i, key in enumerate(keys)
    }
    worst = max(errors, key=errors.get)
    ny, nx = data.shape
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "cavity_predictions.npz", x=data.x, y=data.y, dvm=data.values,
        gaussian=predicted.reshape(ny, nx, len(keys)), keys=np.asarray(keys),
    )
    metrics = {"max_relative_l2": errors[worst], "max_field": worst, "relative_l2": errors}
    (out / "cavity_errors.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
