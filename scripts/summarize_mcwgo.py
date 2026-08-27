#!/usr/bin/env python3
from __future__ import annotations

"""Aggregate completed MCWGO folds into machine-readable and visual comparisons."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHOD_ORDER = {
    "legacy_polynomial": 0,
    "rbf_euclidean": 1,
    "gmm_wasserstein": 2,
    "mcwgo_projected": 3,
}
DISPLAY = {
    "legacy_polynomial": "Polynomial",
    "rbf_euclidean": "OT-register + RBF",
    "gmm_wasserstein": "GMM-Wasserstein",
    "mcwgo_projected": "MCWGO projected",
}


def _collect(root: Path) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    raw: list[dict] = []
    for path in sorted(root.glob("holdout_*/stage5_evaluation/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw.append(payload)
        holdout = payload["holdout"]
        for method, metrics in payload["methods"].items():
            row = {
                "holdout": holdout["name"],
                "mach": float(holdout["mach"]),
                "method": method,
                "phase_relative_l2": metrics["phase_relative_l2"],
                "phase_quadrature_relative_l2": metrics["phase_quadrature_relative_l2"],
                "projection_enabled": metrics["projection"]["enabled"],
                "projection_failure_count": metrics["projection"]["failure_count"],
                "projection_max_relative_residual": metrics["projection"]["max_relative_residual"],
            }
            row.update({f"moment_{key}": value for key, value in metrics["moment_relative_l2"].items()})
            rows.append(row)
    rows.sort(key=lambda item: (item["mach"], METHOD_ORDER.get(item["method"], 99), item["method"]))
    return rows, raw


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "holdout",
        "mach",
        "method",
        "phase_relative_l2",
        "phase_quadrature_relative_l2",
        *sorted({key for row in rows for key in row if key.startswith("moment_")}),
        "projection_enabled",
        "projection_failure_count",
        "projection_max_relative_residual",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _label(value: float) -> str:
    if not np.isfinite(value):
        return "--"
    percent = 100.0 * value
    if percent >= 1000.0 or (percent > 0.0 and percent < 0.01):
        return f"{percent:.1e}%"
    if percent >= 100.0:
        return f"{percent:.0f}%"
    return f"{percent:.1f}%"


def _plot(path: Path, rows: list[dict]) -> None:
    preferred = [
        ("phase_quadrature_relative_l2", r"$f$ (quadrature)"),
        ("moment_rho", r"$\rho$"),
        ("moment_ux", r"$u_x$"),
        ("moment_T", r"$T$"),
        ("moment_qx", r"$q_x$"),
        ("moment_sig", r"$\sigma_{xx}$"),
        ("moment_M300", r"$M_{300}$"),
        ("moment_M400neq", r"$M_{400}^{neq}$"),
    ]
    columns = [(key, label) for key, label in preferred if any(key in row for row in rows)]
    if not columns:
        return
    values = np.full((len(rows), len(columns)), np.nan, dtype=np.float64)
    for i, row in enumerate(rows):
        for j, (key, _) in enumerate(columns):
            if key in row:
                values[i, j] = float(row[key])
    finite_positive = values[np.isfinite(values) & (values > 0.0)]
    floor = max(float(finite_positive.min()) if finite_positive.size else 1.0e-6, 1.0e-8)
    image_values = np.log10(np.clip(values, floor, 1.0e4))
    figure_height = max(3.4, 0.48 * len(rows) + 1.4)
    fig, ax = plt.subplots(figsize=(1.38 * len(columns) + 2.7, figure_height), constrained_layout=True)
    image = ax.imshow(image_values, aspect="auto", cmap="viridis", vmin=-4.0, vmax=2.0)
    ax.set_xticks(np.arange(len(columns)), [label for _, label in columns])
    ax.set_yticks(
        np.arange(len(rows)),
        [f"{row['holdout']} · {DISPLAY.get(row['method'], row['method'])}" for row in rows],
    )
    for i in range(len(rows)):
        for j in range(len(columns)):
            value = values[i, j]
            if np.isfinite(value):
                color = "white" if image_values[i, j] < -1.5 or image_values[i, j] > 1.1 else "black"
                ax.text(j, i, _label(value), ha="center", va="center", fontsize=7.5, color=color)
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label(r"$\log_{10}$ relative $L_2$ error")
    ax.set_title("Strict leave-one-Mach-out transport-fidelity audit")
    ax.tick_params(axis="x", rotation=25)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize MCWGO leave-one-Mach-out folds")
    parser.add_argument("--root", default="runs/mcwgo")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output = Path(args.output).resolve() if args.output else root / "summary"
    rows, raw = _collect(root)
    if not rows:
        raise SystemExit(f"No completed MCWGO metrics found under {root}")
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "comparison.csv", rows)
    (output / "comparison.json").write_text(
        json.dumps({"rows": rows, "folds": raw}, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    _plot(output / "comparison.png", rows)
    print(f"MCWGO_SUMMARY_OK {output}")


if __name__ == "__main__":
    main()
