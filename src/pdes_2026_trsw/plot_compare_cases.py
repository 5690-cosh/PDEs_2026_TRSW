#!/usr/bin/env python3
"""Compare one TRSW time-series diagnostic across experiment cases.

The script is independent of visualise.py and the solver. It reads the
saved NetCDF diagnostics directly from paths of the form

    experiments/<CASE>/nx128_dt0p0025_save010/trsw_<CASE>.nc

Spatial diagnostic fields are reduced to one scalar per saved time before
plotting. In particular, potential_vorticity and pv_source use domain RMS.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

CASES = (
    "S0_B0", "S0_B1", "S0_B2",
    "S1_B0", "S1_B1", "S1_B2",
    "S2_B0", "S2_B1", "S2_B2",
)

RUN_DIR = "nx128_dt0p0025_save010"

# User-facing diagnostic name -> (NetCDF variable, reduction, y label, title label)
DIAGNOSTICS = {
    "potential_vorticity_rms": (
        "potential_vorticity", "rms", r"$q_{\rm RMS}$", "Potential vorticity RMS"
    ),
    "pv_source_rms": (
        "pv_source", "rms", r"$(S_q)_{\rm RMS}$", "PV source RMS"
    ),
    "relative_vorticity_rms": (
        "relative_vorticity", "rms", r"$\zeta_{\rm RMS}$", "Relative vorticity RMS"
    ),
    "enstrophy": (
        "enstrophy", "identity", r"$\mathcal{Z}$", "Enstrophy"
    ),
    "circulation_positive": (
        "circulation_positive", "identity", r"$\Gamma_{+}$", "Positive circulation"
    ),
    "circulation_negative": (
        "circulation_negative", "identity", r"$\Gamma_{-}$", "Negative circulation"
    ),
    "circulation_net": (
        "circulation_net", "identity", r"$\Gamma_{\rm net}$", "Net circulation"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot one selected TRSW time-series diagnostic for several experiment "
            "cases on a single axes."
        )
    )
    parser.add_argument(
        "--diagnostic",
        required=True,
        choices=tuple(DIAGNOSTICS),
        help="Diagnostic to compare.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=list(CASES),
        metavar="CASE",
        help="Cases to plot. Default: all nine factorial cases.",
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=Path("experiments"),
        help="Root experiments directory (default: experiments).",
    )
    parser.add_argument(
        "--run-dir",
        default=RUN_DIR,
        help=f"Run subdirectory within each case (default: {RUN_DIR}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output PNG path. Default: <experiments-dir>/comparisons/"
            "compare_<diagnostic>.png"
        ),
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI (default: 300).")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of an existing output file.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure interactively after saving.",
    )
    return parser.parse_args()


def validate_cases(cases: list[str]) -> None:
    unknown = sorted(set(cases) - set(CASES))
    if unknown:
        raise ValueError(f"Unknown case IDs: {unknown}. Allowed cases: {list(CASES)}")
    if len(cases) != len(set(cases)):
        raise ValueError("Duplicate case IDs are not allowed.")


def case_path(root: Path, run_dir: str, case: str) -> Path:
    return root / case / run_dir / f"trsw_{case}.nc"


def time_values(ds: xr.Dataset, path: Path) -> np.ndarray:
    if "time" not in ds:
        raise KeyError(f"{path}: missing required 'time' coordinate/variable")
    time = np.asarray(ds["time"].values, dtype=float).squeeze()
    if time.ndim != 1:
        raise ValueError(f"{path}: expected 1-D time coordinate, got shape {time.shape}")
    if not np.all(np.isfinite(time)):
        raise ValueError(f"{path}: time contains non-finite values")
    if np.any(np.diff(time) <= 0.0):
        raise ValueError(f"{path}: time coordinate is not strictly increasing")
    return time


def reduce_identity(da: xr.DataArray, time_size: int, path: Path) -> np.ndarray:
    vals = np.asarray(da.values, dtype=float).squeeze()
    if vals.ndim != 1 or vals.shape[0] != time_size:
        raise ValueError(
            f"{path}: scalar diagnostic '{da.name}' should reduce to shape "
            f"({time_size},), got {vals.shape}"
        )
    return vals


def reduce_rms(da: xr.DataArray, time_size: int, path: Path) -> np.ndarray:
    if "time" not in da.dims:
        raise ValueError(f"{path}: spatial field '{da.name}' has no 'time' dimension")
    spatial_dims = tuple(dim for dim in da.dims if dim != "time")
    if not spatial_dims:
        raise ValueError(f"{path}: '{da.name}' is not a spatial field")
    rms = np.sqrt((da.astype(float) ** 2).mean(dim=spatial_dims, skipna=False))
    vals = np.asarray(rms.values, dtype=float).squeeze()
    if vals.ndim != 1 or vals.shape[0] != time_size:
        raise ValueError(
            f"{path}: RMS of '{da.name}' should have shape ({time_size},), "
            f"got {vals.shape}"
        )
    return vals


REDUCERS: dict[str, Callable[[xr.DataArray, int, Path], np.ndarray]] = {
    "identity": reduce_identity,
    "rms": reduce_rms,
}


def load_series(
    path: Path,
    variable: str,
    reduction: str,
) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"NetCDF output not found: {path}")

    with xr.open_dataset(path) as ds:
        time = time_values(ds, path)
        if variable not in ds:
            available = ", ".join(sorted(ds.data_vars))
            raise KeyError(
                f"{path}: missing variable '{variable}'. Available variables: {available}"
            )
        series = REDUCERS[reduction](ds[variable], len(time), path)

    if not np.all(np.isfinite(series)):
        bad = int(np.size(series) - np.count_nonzero(np.isfinite(series)))
        raise ValueError(f"{path}: reduced series '{variable}' contains {bad} non-finite value(s)")
    return time, series


def validate_common_time(
    reference_case: str,
    reference_time: np.ndarray,
    case: str,
    time: np.ndarray,
) -> None:
    if reference_time.shape != time.shape or not np.allclose(
        reference_time, time, rtol=0.0, atol=1.0e-12
    ):
        raise ValueError(
            f"Time grids differ between {reference_case} and {case}. "
            "Direct overlap comparison requires the same retained times."
        )


def main() -> None:
    args = parse_args()
    validate_cases(args.cases)

    variable, reduction, ylabel, title_label = DIAGNOSTICS[args.diagnostic]

    if args.output is None:
        output = args.experiments_dir / "comparisons" / f"compare_{args.diagnostic}.png"
    else:
        output = args.output

    if output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output}. Use --overwrite to replace it."
        )
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.0, 5.0))

    ref_case = None
    ref_time = None
    loaded = []

    for case in args.cases:
        path = case_path(args.experiments_dir, args.run_dir, case)
        time, series = load_series(path, variable, reduction)

        if ref_time is None:
            ref_case = case
            ref_time = time
        else:
            validate_common_time(ref_case, ref_time, case, time)

        ax.plot(time, series, label=case)
        loaded.append((case, path))

    ax.set_xlabel("Time")
    ax.set_ylabel(ylabel)
    ax.set_title(f"TRSW experiment comparison: {title_label}")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=3 if len(args.cases) > 6 else 2)
    fig.tight_layout()

    fig.savefig(output, dpi=args.dpi, bbox_inches="tight")

    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"Failed to create a non-empty output file: {output}")

    print(f"Diagnostic: {args.diagnostic}")
    print(f"NetCDF variable: {variable}")
    print(f"Reduction: {reduction}")
    print("Cases:")
    for case, path in loaded:
        print(f"  {case}: {path}")
    print(f"Saved: {output}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
