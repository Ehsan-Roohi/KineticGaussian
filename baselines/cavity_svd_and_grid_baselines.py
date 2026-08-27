#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(aa - bb) / (np.linalg.norm(bb) + 1.0e-300))


def bilinear(xc: np.ndarray, yc: np.ndarray, zc: np.ndarray, xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
    ix = np.searchsorted(xc, xq, side="right") - 1
    iy = np.searchsorted(yc, yq, side="right") - 1
    ix = np.clip(ix, 0, len(xc) - 2)
    iy = np.clip(iy, 0, len(yc) - 2)
    x0, x1 = xc[ix], xc[ix + 1]
    y0, y1 = yc[iy], yc[iy + 1]
    tx = (xq - x0) / (x1 - x0 + 1.0e-300)
    ty = (yq - y0) / (y1 - y0 + 1.0e-300)
    z00 = zc[iy, ix]
    z10 = zc[iy, ix + 1]
    z01 = zc[iy + 1, ix]
    z11 = zc[iy + 1, ix + 1]
    return (1 - tx) * (1 - ty) * z00 + tx * (1 - ty) * z10 + (1 - tx) * ty * z01 + tx * ty * z11


def main() -> None:
    ap = argparse.ArgumentParser(description="Gaussian vs matched-grid and per-field SVD cavity baselines")
    ap.add_argument("--pred-npz", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    p = np.load(args.pred_npz, allow_pickle=True)
    X = np.asarray(p["x"], dtype=np.float64)
    Y = np.asarray(p["y"], dtype=np.float64)
    D = np.asarray(p["dvm"], dtype=np.float64)
    G = np.asarray(p["gaussian"], dtype=np.float64)
    keys = [str(k) for k in p["keys"]]
    ny, nx, nf = D.shape
    if X.shape != (ny, nx) or Y.shape != (ny, nx):
        raise ValueError("Unexpected physical-grid shape")
    x = X[0, :]
    y = Y[:, 0]
    if not (np.allclose(X, x[None, :]) and np.allclose(Y, y[:, None])):
        raise ValueError("Cavity grid is not tensor-product")

    budget = 24 * args.N + 20

    # Conventional regular-grid interpolation under the same total-value budget.
    nc = max(2, int(math.floor(math.sqrt(budget / nf))))
    ix = np.unique(np.rint(np.linspace(0, nx - 1, nc)).astype(int))
    iy = np.unique(np.rint(np.linspace(0, ny - 1, nc)).astype(int))
    grid_stored = int(len(ix) * len(iy) * nf)
    B = np.empty_like(D)
    for j in range(nf):
        zc = D[np.ix_(iy, ix, [j])][:, :, 0]
        B[:, :, j] = bilinear(x[ix], y[iy], zc, X, Y)

    # Mean-centered, per-field matrix SVD. Storage is counted explicitly.
    per_rank_storage = nf * (ny + nx + 1)
    rank = max(1, int((budget - nf) // per_rank_storage))
    svd_stored = int(nf + rank * per_rank_storage)
    SVD = np.empty_like(D)
    singular_values: Dict[str, List[float]] = {}
    for j, key in enumerate(keys):
        mean = float(np.mean(D[:, :, j]))
        A = D[:, :, j] - mean
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        rr = min(rank, len(s))
        SVD[:, :, j] = mean + (U[:, :rr] * s[:rr][None, :]) @ Vt[:rr, :]
        singular_values[key] = s[: min(10, len(s))].tolist()

    methods = {
        "Gaussian": (G, budget),
        "Matched-grid bilinear": (B, grid_stored),
        f"Per-field SVD rank {rank}": (SVD, svd_stored),
    }

    rows = []
    summary = {
        "case": args.case,
        "input": args.pred_npz,
        "physical_grid": [ny, nx],
        "fields": nf,
        "gaussian_N": args.N,
        "gaussian_parameter_budget": budget,
        "matched_grid": [len(iy), len(ix)],
        "matched_grid_stored_values": grid_stored,
        "svd_rank_per_field": rank,
        "svd_stored_values": svd_stored,
        "methods": {},
        "leading_singular_values": singular_values,
    }

    for name, (A, stored) in methods.items():
        errors = {key: rel_l2(A[:, :, j], D[:, :, j]) for j, key in enumerate(keys)}
        max_field = max(errors, key=errors.get)
        summary["methods"][name] = {
            "stored_values": int(stored),
            "max_all": float(errors[max_field]),
            "max_field": max_field,
            "errors": errors,
        }
        for key in keys:
            rows.append({
                "case": args.case,
                "N": args.N,
                "method": name,
                "field": key,
                "rel_L2": errors[key],
                "stored_values": int(stored),
                "gaussian_budget": budget,
            })

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "field_errors.csv", "w", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    with open(out / "summary.csv", "w", newline="") as fp:
        wr = csv.writer(fp)
        wr.writerow(["case", "N", "method", "max_all", "max_field", "stored_values", "gaussian_budget"])
        for name, result in summary["methods"].items():
            wr.writerow([
                args.case,
                args.N,
                name,
                result["max_all"],
                result["max_field"],
                result["stored_values"],
                budget,
            ])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = list(summary["methods"])
        vals = [100.0 * summary["methods"][n]["max_all"] for n in names]
        plt.figure(figsize=(6.5, 4.0))
        plt.bar(np.arange(len(names)), vals)
        plt.xticks(np.arange(len(names)), names, rotation=20, ha="right")
        plt.ylabel("Maximum relative field error [%]")
        plt.title(args.case)
        plt.tight_layout()
        plt.savefig(out / "cavity_baseline_max_error.pdf")
        plt.close()
    except Exception as exc:
        print(f"Plotting skipped: {exc}")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
