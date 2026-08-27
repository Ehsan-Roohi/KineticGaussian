from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


DEFAULT_CAVITY_FIELDS = (
    "RHO", "U", "V", "T", "QX", "QY", "THETAX", "THETAY", "THETAZ",
    "SIGXX", "SIGYY", "SIGXY", "M3X", "M3Y", "SX", "SY", "M4X",
    "M4Y", "KX", "KY",
)


@dataclass(frozen=True)
class CavityFieldData:
    x: np.ndarray
    y: np.ndarray
    values: np.ndarray
    keys: tuple[str, ...]

    @property
    def shape(self) -> tuple[int, int]:
        return self.x.shape

    def flattened(self) -> tuple[np.ndarray, np.ndarray]:
        xy = np.column_stack((self.x.reshape(-1), self.y.reshape(-1)))
        return xy, self.values.reshape(-1, self.values.shape[-1])


def _tecplot_header(lines: list[str]) -> tuple[list[str], int, int, int]:
    variables_line = next((line for line in lines[:12] if "VARIABLES" in line.upper()), None)
    zone_index = next((i for i, line in enumerate(lines[:20]) if "ZONE" in line.upper()), None)
    if variables_line is None or zone_index is None:
        raise ValueError("Expected Tecplot VARIABLES and ZONE headers")

    quoted = re.findall(r'[\"\']([^\"\']+)[\"\']', variables_line)
    if quoted:
        variables = [item.strip().upper() for item in quoted]
    else:
        rhs = variables_line.split("=", 1)[-1]
        variables = [item.strip().upper() for item in rhs.split(",") if item.strip()]

    zone = lines[zone_index]
    match_i = re.search(r"\bI\s*=\s*(\d+)", zone, flags=re.IGNORECASE)
    match_j = re.search(r"\bJ\s*=\s*(\d+)", zone, flags=re.IGNORECASE)
    if not match_i or not match_j:
        raise ValueError(f"Could not parse Tecplot grid dimensions from: {zone.strip()}")
    return variables, int(match_i.group(1)), int(match_j.group(1)), zone_index + 1


def read_tecplot_block(path: str | Path, keys: Sequence[str] = DEFAULT_CAVITY_FIELDS) -> CavityFieldData:
    source = Path(path)
    lines = source.read_text().splitlines()
    variables, nx, ny, data_start = _tecplot_header(lines)
    payload = np.fromstring("\n".join(lines[data_start:]), sep=" ", dtype=np.float64)
    expected = len(variables) * nx * ny
    if payload.size != expected:
        raise ValueError(f"Expected {expected} Tecplot values, found {payload.size} in {source}")

    blocks = payload.reshape(len(variables), ny, nx)
    by_name = {name: blocks[index] for index, name in enumerate(variables)}
    requested = tuple(str(key).upper() for key in keys)
    missing = [key for key in ("X", "Y", *requested) if key not in by_name]
    if missing:
        raise KeyError(f"Missing Tecplot variables: {missing}")
    values = np.stack([by_name[key] for key in requested], axis=-1)
    return CavityFieldData(by_name["X"], by_name["Y"], values, requested)


def read_cavity_npz(path: str | Path, keys: Sequence[str] | None = None) -> CavityFieldData:
    with np.load(Path(path), allow_pickle=False) as archive:
        x = np.asarray(archive["x"], dtype=np.float64)
        y = np.asarray(archive["y"], dtype=np.float64)
        value_name = "dvm" if "dvm" in archive.files else "values"
        values = np.asarray(archive[value_name], dtype=np.float64)
        stored_keys = tuple(str(item).upper() for item in archive["keys"])

    if x.shape != y.shape or values.shape[:2] != x.shape:
        raise ValueError("Cavity NPZ requires x/y grids and values shaped (ny,nx,nfields)")
    if keys is None:
        return CavityFieldData(x, y, values, stored_keys)
    requested = tuple(str(key).upper() for key in keys)
    index = {key: i for i, key in enumerate(stored_keys)}
    missing = [key for key in requested if key not in index]
    if missing:
        raise KeyError(f"Missing NPZ fields: {missing}")
    selected = np.stack([values[..., index[key]] for key in requested], axis=-1)
    return CavityFieldData(x, y, selected, requested)


def load_cavity_fields(path: str | Path, keys: Sequence[str] = DEFAULT_CAVITY_FIELDS) -> CavityFieldData:
    source = Path(path)
    if source.suffix.lower() == ".npz":
        return read_cavity_npz(source, keys)
    return read_tecplot_block(source, keys)
