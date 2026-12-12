"""Static diagnostic plots for saved TRSW NetCDF experiments.

Produces either:
  1. A two-panel time-series figure for enstrophy and circulation.
  2. A four-panel spatial snapshot at a requested saved time containing
     relative vorticity, signed Jacobian, potential vorticity, and PV source.

The script reads diagnostics already stored in the NetCDF output and does not
recompute the TRSW diagnostics.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from netCDF4 import Dataset


DEFAULT_VARIANT = "nx128_dt0p0025_save010"
SPATIAL_FIELDS = (
    ("relative_vorticity", r"Relative vorticity $\zeta$"),
    ("signed_jacobian", r"Signed Jacobian $J(D,\theta)$"),
    ("potential_vorticity", r"Potential vorticity $q$"),
    ("pv_source", r"PV source $S_q$"),
)


def experiment_path(root: Path, case: str, variant: str) -> Path:
    return root / case / variant / f"trsw_{case}.nc"


def require_variables(ds: Dataset, names: tuple[str, ...]) -> None:
    missing = [name for name in names if name not in ds.variables]
    if missing:
        raise KeyError("NetCDF file is missing required variable(s): " + ", ".join(missing))


def nearest_time_index(times: np.ndarray, requested: float) -> int:
    if requested < times[0] or requested > times[-1]:
        raise ValueError(
            f"Requested time {requested:g} is outside saved range "
            f"[{times[0]:g}, {times[-1]:g}]."
        )
    return int(np.argmin(np.abs(times - requested)))


def finite_minmax(field: np.ndarray, name: str) -> tuple[float, float]:
    finite = field[np.isfinite(field)]
    if finite.size == 0:
        raise ValueError(f"{name} contains no finite values at selected time")
    return float(finite.min()), float(finite.max())


def symmetric_norm(field: np.ndarray, name: str) -> TwoSlopeNorm:
    lo, hi = finite_minmax(field, name)
    limit = max(abs(lo), abs(hi))
    if limit == 0.0:
        # A nonzero fallback gives a meaningful neutral plot for exactly-zero fields.
        limit = 1.0
    return TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)


def plot_timeseries(ds: Dataset, case: str):
    names = (
        "time",
        "enstrophy",
        "circulation_positive",
        "circulation_negative",
        "circulation_net",
        "potential_vorticity",
        "pv_source",
    )
    require_variables(ds, names)

    t = np.asarray(ds.variables["time"][:], dtype=float)
    enstrophy = np.asarray(ds.variables["enstrophy"][:], dtype=float)
    gamma_pos = np.asarray(ds.variables["circulation_positive"][:], dtype=float)
    gamma_neg = np.asarray(ds.variables["circulation_negative"][:], dtype=float)
    gamma_net = np.asarray(ds.variables["circulation_net"][:], dtype=float)
    q = np.ma.filled(ds.variables["potential_vorticity"][:], np.nan).astype(float)
    pv_source = np.ma.filled(ds.variables["pv_source"][:], np.nan).astype(float)

    # Spatial diagnostics are fields, so their time-series representation is
    # the domain RMS at each saved time. This preserves sign-independent
    # activity while avoiding an arbitrary single grid-point sample.
    q_rms = np.sqrt(np.nanmean(q**2, axis=(1, 2)))
    pv_source_rms = np.sqrt(np.nanmean(pv_source**2, axis=(1, 2)))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    ax_z, ax_g, ax_q, ax_sq = axes.flat

    ax_z.plot(t, enstrophy, color="black", linewidth=1.6)
    ax_z.set_ylabel(r"Enstrophy $\mathcal{Z}$")
    ax_z.set_title("Enstrophy")
    ax_z.grid(alpha=0.25)

    ax_g.plot(t, gamma_pos, label=r"$\Gamma_{+}$", linewidth=1.5)
    ax_g.plot(t, gamma_neg, label=r"$\Gamma_{-}$", linewidth=1.5)
    ax_g.plot(t, gamma_net, label=r"$\Gamma_{\mathrm{net}}$", linewidth=1.5)
    ax_g.axhline(0.0, color="black", linewidth=0.7, alpha=0.6)
    ax_g.set_xlabel("Time")
    ax_g.set_ylabel("Circulation")
    ax_g.set_title("Relative-vorticity circulation")
    ax_g.legend()
    ax_g.grid(alpha=0.25)

    ax_q.plot(t, q_rms, color="tab:green", linewidth=1.5)
    ax_q.set_xlabel("Time")
    ax_q.set_ylabel(r"RMS potential vorticity")
    ax_q.set_title(r"Potential vorticity $q$: domain RMS")
    ax_q.grid(alpha=0.25)

    ax_sq.plot(t, pv_source_rms, color="tab:purple", linewidth=1.5)
    ax_sq.set_xlabel("Time")
    ax_sq.set_ylabel(r"RMS PV source")
    ax_sq.set_title(r"PV source $S_q$: domain RMS")
    ax_sq.grid(alpha=0.25)

    fig.suptitle(f"{case}: diagnostic time series")
    fig.tight_layout()
    return fig


def plot_snapshot(ds: Dataset, case: str, requested_time: float):
    require_variables(ds, ("time", "x", "y") + tuple(name for name, _ in SPATIAL_FIELDS))

    times = np.asarray(ds.variables["time"][:], dtype=float)
    x = np.asarray(ds.variables["x"][:], dtype=float)
    y = np.asarray(ds.variables["y"][:], dtype=float)
    index = nearest_time_index(times, requested_time)
    actual_time = float(times[index])

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)

    for ax, (name, title) in zip(axes.flat, SPATIAL_FIELDS):
        field = np.ma.filled(ds.variables[name][index, :, :], np.nan).astype(float)

        if name in {"relative_vorticity", "signed_jacobian", "pv_source"}:
            norm = symmetric_norm(field, name)
            mesh = ax.pcolormesh(x, y, field, shading="auto", cmap="RdBu_r", norm=norm)
        else:
            lo, hi = finite_minmax(field, name)
            if lo == hi:
                delta = max(abs(lo) * 1.0e-6, 1.0e-12)
                lo, hi = lo - delta, hi + delta
            mesh = ax.pcolormesh(x, y, field, shading="auto", cmap="viridis", vmin=lo, vmax=hi)

        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        fig.colorbar(mesh, ax=ax)

    fig.suptitle(f"{case}: diagnostics at t = {actual_time:g}")
    return fig, actual_time


def time_token(value: float) -> str:
    return f"{value:.3f}".replace("-", "m").replace(".", "p")


def output_path(input_path: Path, case: str, mode: str, actual_time: float | None, output: Path | None) -> Path:
    if output is not None:
        return output
    if mode == "timeseries":
        return input_path.parent / f"{case}_timeseries.png"
    return input_path.parent / f"{case}_diagnostics_t{time_token(float(actual_time))}.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create static plots from saved TRSW NetCDF output.")
    parser.add_argument("--case", required=True, help="Experiment case ID, e.g. S0_B1")
    parser.add_argument("--mode", choices=("timeseries", "snapshot"), required=True)
    parser.add_argument("--time", type=float, help="Requested nondimensional time for snapshot mode")
    parser.add_argument("--root", type=Path, default=Path("experiments"), help="Experiment output root")
    parser.add_argument("--variant", default=DEFAULT_VARIANT, help="Numerical-variant directory")
    parser.add_argument("--input", type=Path, help="Explicit NetCDF path; overrides root/case/variant")
    parser.add_argument("--output", type=Path, help="Explicit PNG output path")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--overwrite", action="store_true", help="Allow replacement of an existing PNG")
    parser.add_argument("--show", action="store_true", help="Display the figure after saving")
    args = parser.parse_args()

    if args.mode == "snapshot" and args.time is None:
        parser.error("--time is required when --mode snapshot is selected")
    if args.mode == "timeseries" and args.time is not None:
        parser.error("--time is only valid with --mode snapshot")
    return args


def main() -> None:
    args = parse_args()
    nc_path = args.input if args.input is not None else experiment_path(args.root, args.case, args.variant)
    nc_path = nc_path.expanduser()
    if not nc_path.is_file():
        raise FileNotFoundError(f"TRSW NetCDF file not found: {nc_path}")

    actual_time = None
    with Dataset(nc_path, "r") as ds:
        if args.mode == "timeseries":
            fig = plot_timeseries(ds, args.case)
        else:
            fig, actual_time = plot_snapshot(ds, args.case, args.time)

    out = output_path(nc_path, args.case, args.mode, actual_time, args.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not args.overwrite:
        plt.close(fig)
        raise FileExistsError(f"Refusing to overwrite existing plot: {out}. Use --overwrite to replace it.")

    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"Input: {nc_path}")
    if args.mode == "snapshot":
        print(f"Requested time: {args.time:g}")
        print(f"Plotted saved time: {actual_time:g}")
    print(f"Saved: {out}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
