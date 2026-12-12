#!/usr/bin/env python3
"""Animate velocity vectors over the signed relative-vorticity field.

Expected TRSW NetCDF variables
-------------------------------
- time: saved times
- u: x-velocity, either cell-centred (time, y, x) or C-grid faces
- v: y-velocity, either cell-centred (time, y, x) or C-grid faces
- relative_vorticity: signed cell-centred field (time, y, x)

The script reads one experiment directly from its NetCDF output and creates
one animation with:
  1. a diverging colour map for zeta = dv/dx - du/dy;
  2. velocity arrows at cell centres;
  3. fixed colour limits across all frames so signs and amplitudes are
     comparable through time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import xarray as xr

RUN_DIR_DEFAULT = "nx128_dt0p0025_save010"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Animate TRSW velocity vectors over relative vorticity."
    )
    parser.add_argument("--case", required=True, help="Case ID, e.g. S2_B2")
    parser.add_argument(
        "--experiments-dir", type=Path, default=Path("experiments"),
        help="Experiment root directory (default: experiments)."
    )
    parser.add_argument(
        "--run-dir", default=RUN_DIR_DEFAULT,
        help=f"Run subdirectory (default: {RUN_DIR_DEFAULT})."
    )
    parser.add_argument(
        "--input", type=Path, default=None,
        help="Explicit NetCDF path. Overrides --experiments-dir and --run-dir."
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output .gif or .mp4. Default: beside NetCDF as CASE_velocity_vorticity.gif."
    )
    parser.add_argument(
        "--stride", type=int, default=6,
        help="Plot every Nth velocity vector in x and y (default: 6)."
    )
    parser.add_argument(
        "--frame-step", type=int, default=1,
        help="Use every Nth saved time as an animation frame (default: 1)."
    )
    parser.add_argument(
        "--fps", type=int, default=15,
        help="Animation frames per second (default: 15)."
    )
    parser.add_argument(
        "--dpi", type=int, default=150,
        help="Saved animation DPI (default: 150)."
    )
    parser.add_argument(
        "--quiver-scale", type=float, default=None,
        help="Matplotlib quiver scale. Default uses automatic scaling."
    )
    parser.add_argument(
        "--vorticity-limit", type=float, default=None,
        help="Symmetric colour limit. Default: maximum absolute finite zeta over all frames."
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Replace an existing output file."
    )
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.input is not None:
        nc_path = args.input
    else:
        nc_path = (
            args.experiments_dir / args.case / args.run_dir /
            f"trsw_{args.case}.nc"
        )
    if args.output is None:
        output = nc_path.parent / f"{args.case}_velocity_vorticity.gif"
    else:
        output = args.output
    return nc_path, output


def find_name(ds: xr.Dataset, candidates: tuple[str, ...], kind: str) -> str:
    for name in candidates:
        if name in ds.variables:
            return name
    raise KeyError(
        f"Could not find {kind}. Tried {candidates}. "
        f"Available variables: {sorted(ds.variables)}"
    )


def time_first(da: xr.DataArray, time_name: str) -> np.ndarray:
    if time_name not in da.dims:
        raise ValueError(f"Variable '{da.name}' has no '{time_name}' dimension: {da.dims}")
    order = (time_name,) + tuple(dim for dim in da.dims if dim != time_name)
    values = np.asarray(da.transpose(*order).values, dtype=float)
    if values.ndim != 3:
        raise ValueError(
            f"Variable '{da.name}' must be 3-D after ordering as (time, y, x); "
            f"got shape {values.shape} with dimensions {order}."
        )
    return values


def centre_velocity_component(field: np.ndarray, target_shape: tuple[int, int], name: str) -> np.ndarray:
    """Map a saved centred or C-grid face component to scalar-cell centres."""
    nt, n1, n2 = field.shape
    ny, nx = target_shape

    if (n1, n2) == (ny, nx):
        return field

    # Common storage: (time, y, x_face) for u or (time, y_face, x) for v.
    if (n1, n2) == (ny, nx + 1):
        return 0.5 * (field[:, :, :-1] + field[:, :, 1:])
    if (n1, n2) == (ny + 1, nx):
        return 0.5 * (field[:, :-1, :] + field[:, 1:, :])

    # Alternative project ordering after transpose may expose (x_face, y).
    if (n1, n2) == (nx + 1, ny):
        centred = 0.5 * (field[:, :-1, :] + field[:, 1:, :])
        return centred.transpose(0, 2, 1)
    if (n1, n2) == (nx, ny + 1):
        centred = 0.5 * (field[:, :, :-1] + field[:, :, 1:])
        return centred.transpose(0, 2, 1)

    raise ValueError(
        f"Cannot map '{name}' shape {field.shape} to vorticity cell shape "
        f"(time, {ny}, {nx})."
    )


def coordinate_1d(ds: xr.Dataset, candidates: tuple[str, ...], size: int) -> np.ndarray:
    for name in candidates:
        if name in ds.variables:
            values = np.asarray(ds[name].values, dtype=float).squeeze()
            if values.ndim == 1 and values.size == size:
                return values
    return np.arange(size, dtype=float)


def load_fields(nc_path: Path):
    if not nc_path.is_file():
        raise FileNotFoundError(f"NetCDF file not found: {nc_path}")

    with xr.open_dataset(nc_path) as ds:
        time_name = find_name(ds, ("time", "t"), "time coordinate")
        zeta_name = find_name(ds, ("relative_vorticity", "zeta"), "relative vorticity")
        u_name = find_name(ds, ("u", "u_velocity", "velocity_x"), "u velocity")
        v_name = find_name(ds, ("v", "v_velocity", "velocity_y"), "v velocity")

        time = np.asarray(ds[time_name].values, dtype=float).squeeze()
        zeta = time_first(ds[zeta_name], time_name)
        u_raw = time_first(ds[u_name], time_name)
        v_raw = time_first(ds[v_name], time_name)

        if time.ndim != 1 or time.size != zeta.shape[0]:
            raise ValueError("Time coordinate is incompatible with the vorticity field.")

        ny, nx = zeta.shape[1:]
        u = centre_velocity_component(u_raw, (ny, nx), u_name)
        v = centre_velocity_component(v_raw, (ny, nx), v_name)

        x = coordinate_1d(ds, ("x", "xc", "x_center"), nx)
        y = coordinate_1d(ds, ("y", "yc", "y_center"), ny)

    for name, field in (("time", time), ("relative_vorticity", zeta), ("u", u), ("v", v)):
        if not np.all(np.isfinite(field)):
            raise ValueError(f"{name} contains non-finite values.")

    return time, x, y, u, v, zeta


def create_velocity_vorticity_animation(
    time: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    zeta: np.ndarray,
    *,
    case: str,
    stride: int = 6,
    frame_step: int = 1,
    fps: int = 15,
    quiver_scale: float | None = None,
    vorticity_limit: float | None = None,
) -> tuple[plt.Figure, animation.FuncAnimation]:
    """Create the velocity-over-vorticity animation.

    Returns the figure and FuncAnimation so callers can save or display it.
    """
    if stride < 1 or frame_step < 1 or fps < 1:
        raise ValueError("stride, frame_step and fps must be positive integers.")

    nt, ny, nx = zeta.shape
    expected = (nt, ny, nx)
    if u.shape != expected or v.shape != expected:
        raise ValueError(f"Centred u and v must both have shape {expected}.")
    if time.size != nt or x.size != nx or y.size != ny:
        raise ValueError("Coordinate lengths do not match field dimensions.")

    limit = float(np.max(np.abs(zeta))) if vorticity_limit is None else float(vorticity_limit)
    if not np.isfinite(limit) or limit <= 0.0:
        limit = 1.0e-12

    frames = np.arange(0, nt, frame_step, dtype=int)
    xx, yy = np.meshgrid(x, y)
    qs = (slice(None, None, stride), slice(None, None, stride))

    fig, ax = plt.subplots(figsize=(8.0, 6.5))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    mesh = ax.pcolormesh(x, y, zeta[frames[0]], shading="auto", cmap="RdBu_r", norm=norm)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(r"Relative vorticity $\zeta$")

    quiver = ax.quiver(
        xx[qs], yy[qs], u[frames[0]][qs], v[frames[0]][qs],
        color="black", pivot="mid", scale=quiver_scale,
        width=0.0025, headwidth=3.5, headlength=4.5,
    )

    speed = np.hypot(u, v)
    representative_speed = float(np.nanpercentile(speed, 90.0))
    if representative_speed > 0.0:
        ax.quiverkey(
            quiver, 0.88, 1.035, representative_speed,
            f"speed = {representative_speed:.3g}", labelpos="E",
            coordinates="axes"
        )

    title = ax.set_title("")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(float(x.min()), float(x.max()))
    ax.set_ylim(float(y.min()), float(y.max()))

    def update(frame_index: int):
        i = int(frame_index)
        mesh.set_array(zeta[i].ravel())
        quiver.set_UVC(u[i][qs], v[i][qs])
        title.set_text(f"{case}: velocity over relative vorticity, t = {time[i]:.3f}")
        return mesh, quiver, title

    update(int(frames[0]))
    anim = animation.FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=1000.0 / fps,
        blit=False,
        repeat=True,
    )
    fig.tight_layout()
    return fig, anim


def save_animation(anim: animation.FuncAnimation, output: Path, fps: int, dpi: int) -> None:
    suffix = output.suffix.lower()
    if suffix not in {".gif", ".mp4"}:
        raise ValueError("Animation output must end in .gif or .mp4.")
    output.parent.mkdir(parents=True, exist_ok=True)

    if suffix == ".gif":
        writer = animation.PillowWriter(fps=fps)
    else:
        if not animation.writers.is_available("ffmpeg"):
            raise RuntimeError(
                "MP4 output requires FFmpeg. Use a .gif output or install FFmpeg."
            )
        writer = animation.FFMpegWriter(fps=fps, bitrate=2400)

    anim.save(output, writer=writer, dpi=dpi)


def main() -> None:
    args = parse_args()
    nc_path, output = resolve_paths(args)

    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {output}. Add --overwrite to replace it.")

    time, x, y, u, v, zeta = load_fields(nc_path)
    fig, anim = create_velocity_vorticity_animation(
        time, x, y, u, v, zeta,
        case=args.case,
        stride=args.stride,
        frame_step=args.frame_step,
        fps=args.fps,
        quiver_scale=args.quiver_scale,
        vorticity_limit=args.vorticity_limit,
    )
    save_animation(anim, output, args.fps, args.dpi)
    plt.close(fig)

    print(f"Input: {nc_path}")
    print(f"Saved: {output}")
    print(f"Frames: {len(np.arange(0, len(time), args.frame_step))}")
    print(f"Velocity-vector stride: {args.stride}")


if __name__ == "__main__":
    main()
