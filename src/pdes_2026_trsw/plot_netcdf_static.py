"""Independent static plotting utility for TRSW NetCDF experiment output.

This script does not import visualise.py or any TRSW model module. It reads the
NetCDF file directly with netCDF4 and writes static Matplotlib figures.

Examples
--------
Spatial snapshots at t=5:
    python plot_netcdf_static.py --case S0_B1 --mode state --time 5
    python plot_netcdf_static.py --case S0_B1 --mode gradients --time 5
    python plot_netcdf_static.py --case S0_B1 --mode forcing --time 5
    python plot_netcdf_static.py --case S0_B1 --mode pvbudget --time 5
    python plot_netcdf_static.py --case S0_B1 --mode jacobian --time 5

Full-run time series:
    python plot_netcdf_static.py --case S0_B1 --mode pvtendency
    python plot_netcdf_static.py --case S0_B1 --mode circulation

Default case path:
    experiments/<case>/nx128_dt0p0025_save010/trsw_<case>.nc
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
from netCDF4 import Dataset


CASES = (
    "S0_B0", "S0_B1", "S0_B2",
    "S1_B0", "S1_B1", "S1_B2",
    "S2_B0", "S2_B1", "S2_B2",
)

SPATIAL_MODES = {
    "state": ("theta", "D"),
    "gradients": ("grad_theta_magnitude", "grad_D_magnitude"),
    "forcing": (
        "misalignment_angle", "signed_jacobian",
        "relative_vorticity", "potential_vorticity",
    ),
    "pvbudget": ("pv_source", "material_pv_tendency", "pv_budget_residual"),
    "jacobian": ("signed_jacobian",),
}

SIGNED = {
    "signed_jacobian", "relative_vorticity", "pv_source",
    "material_pv_tendency", "pv_budget_residual",
}

NONNEGATIVE = {"theta", "D", "grad_theta_magnitude", "grad_D_magnitude"}

LABELS = {
    "theta": r"$\theta$",
    "D": r"$D$",
    "grad_theta_magnitude": r"$|\nabla\theta|$",
    "grad_D_magnitude": r"$|\nabla D|$",
    "misalignment_angle": r"misalignment angle",
    "signed_jacobian": r"$J(D,\theta)$",
    "relative_vorticity": r"$\zeta$",
    "potential_vorticity": r"$q$",
    "pv_source": r"$S_q$",
    "material_pv_tendency": r"$Dq/Dt$",
    "pv_budget_residual": r"PV budget residual",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, help="Experiment case ID.")
    parser.add_argument("--input", type=Path, help="Explicit NetCDF path.")
    parser.add_argument(
        "--experiment-root", type=Path, default=Path("experiments"),
        help="Experiment root used with --case (default: experiments).",
    )
    parser.add_argument(
        "--run-dir", default="nx128_dt0p0025_save010",
        help="Run-directory name inside each case directory.",
    )
    parser.add_argument(
        "--mode", required=True,
        choices=tuple(SPATIAL_MODES) + ("pvtendency", "circulation"),
    )
    time_group = parser.add_mutually_exclusive_group()
    time_group.add_argument(
        "--time", type=float,
        help="Physical time for a spatial mode; nearest saved time is used.",
    )
    time_group.add_argument(
        "--time-index", type=int,
        help="Saved-record index for a spatial mode; -1 is final record.",
    )
    parser.add_argument("--output", type=Path, help="PNG/PDF/SVG output path.")
    parser.add_argument("--output-dir", type=Path, default=Path("static_plots"))
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--show", action="store_true", help="Display after saving.")
    return parser.parse_args(argv)


def resolve_input(args):
    if args.input is not None:
        return args.input
    if args.case is None:
        raise ValueError("Provide either --case or --input.")
    return (
        args.experiment_root / args.case / args.run_dir /
        f"trsw_{args.case}.nc"
    )


def read_variable(ds, name):
    if name not in ds.variables:
        available = ", ".join(sorted(ds.variables))
        raise KeyError(f"NetCDF variable {name!r} not found. Available: {available}")
    return np.asarray(ds.variables[name][:], dtype=float)


def resolve_time_index(time, requested_time=None, time_index=None):
    if requested_time is not None:
        return int(np.argmin(np.abs(time - requested_time)))
    if time_index is None:
        return len(time) - 1
    idx = int(time_index)
    if idx < 0:
        idx += len(time)
    if not 0 <= idx < len(time):
        raise IndexError(f"time index {time_index} outside 0..{len(time)-1}")
    return idx


def extent_from_xy(x, y):
    if len(x) < 2 or len(y) < 2:
        return [x[0]-0.5, x[0]+0.5, y[0]-0.5, y[0]+0.5]
    dx = float(np.mean(np.diff(x)))
    dy = float(np.mean(np.diff(y)))
    return [x[0]-dx/2, x[-1]+dx/2, y[0]-dy/2, y[-1]+dy/2]


def norm_and_cmap(name, data):
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        raise ValueError(f"{name} contains no finite values")
    if name == "misalignment_angle":
        return Normalize(vmin=0.0, vmax=np.pi), "viridis"
    if name in SIGNED:
        amp = float(np.max(np.abs(finite)))
        amp = amp if amp > 0 else 1.0
        return TwoSlopeNorm(vmin=-amp, vcenter=0.0, vmax=amp), "RdBu_r"
    if name in NONNEGATIVE:
        vmin, vmax = float(np.min(finite)), float(np.max(finite))
        if vmax <= vmin:
            vmax = vmin + max(1e-12, abs(vmin)*1e-12)
        return Normalize(vmin=vmin, vmax=vmax), "viridis"
    vmin, vmax = float(np.min(finite)), float(np.max(finite))
    if vmin < 0 < vmax:
        amp = max(abs(vmin), abs(vmax))
        return TwoSlopeNorm(vmin=-amp, vcenter=0.0, vmax=amp), "RdBu_r"
    if vmax <= vmin:
        vmax = vmin + max(1e-12, abs(vmin)*1e-12)
    return Normalize(vmin=vmin, vmax=vmax), "viridis"


def spatial_figure(ds, names, time, index):
    x, y = read_variable(ds, "x"), read_variable(ds, "y")
    n = len(names)
    ncols = min(2, n)
    nrows = int(np.ceil(n/ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6.2*ncols, 5.0*nrows),
        squeeze=False, constrained_layout=True,
    )
    axes = axes.ravel()
    extent = extent_from_xy(x, y)
    for ax, name in zip(axes, names):
        values = read_variable(ds, name)
        if values.ndim != 3:
            raise ValueError(f"{name} must have (time,y,x) dimensions; got {values.shape}")
        field = values[index]
        norm, cmap = norm_and_cmap(name, field)
        image = ax.imshow(
            field, origin="lower", extent=extent, aspect="equal",
            cmap=cmap, norm=norm,
        )
        ax.set_title(f"{LABELS.get(name, name)}, t={time[index]:.3f}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(image, ax=ax, shrink=0.85)
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig


def pv_tendency_figure(ds, time):
    source = read_variable(ds, "pv_source_rms")
    tendency = read_variable(ds, "material_pv_tendency_rms")
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    ax.plot(time, source, label="PV source RMS", linewidth=1.8)
    ax.plot(time, tendency, label="Material PV tendency RMS", linewidth=1.8)
    ax.set_xlabel("time")
    ax.set_ylabel("RMS magnitude")
    ax.set_title("PV source and material PV tendency")
    ax.grid(alpha=0.3)
    ax.legend()
    return fig


def circulation_figure(ds, time):
    positive = read_variable(ds, "circulation_positive")
    negative = read_variable(ds, "circulation_negative")
    net = read_variable(ds, "circulation_net")
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    ax.plot(time, positive, label=r"$\Gamma_+$", linewidth=1.8)
    ax.plot(time, negative, label=r"$\Gamma_-$", linewidth=1.8)
    ax.plot(time, net, label=r"$\Gamma_{net}$", linewidth=1.8)
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("time")
    ax.set_ylabel("circulation")
    ax.set_title("Positive, negative, and net circulation")
    ax.grid(alpha=0.3)
    ax.legend()
    return fig


def default_output(args, input_path, time=None, index=None):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    case = args.case or input_path.stem.replace("trsw_", "")
    if args.mode in SPATIAL_MODES:
        stamp = f"t{time[index]:.3f}".replace(".", "p")
        return args.output_dir / f"{case}_{args.mode}_{stamp}.png"
    return args.output_dir / f"{case}_{args.mode}.png"


def main(argv=None):
    args = parse_args(argv)
    input_path = resolve_input(args)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if args.mode in ("pvtendency", "circulation") and (
        args.time is not None or args.time_index is not None
    ):
        raise ValueError(f"--mode {args.mode} is a full-run time series; omit time selection")

    with Dataset(input_path, "r") as ds:
        time = read_variable(ds, "time")
        if args.mode in SPATIAL_MODES:
            index = resolve_time_index(time, args.time, args.time_index)
            fig = spatial_figure(ds, SPATIAL_MODES[args.mode], time, index)
        elif args.mode == "pvtendency":
            index = None
            fig = pv_tendency_figure(ds, time)
        else:
            index = None
            fig = circulation_figure(ds, time)

    output = args.output or default_output(args, input_path, time, index)
    if output.suffix.lower() in {".gif", ".mp4"}:
        raise ValueError("This utility creates static figures only; use PNG, PDF, or SVG")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args.dpi)
    print(f"Saved {output}")
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
