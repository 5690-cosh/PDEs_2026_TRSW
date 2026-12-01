"""visualise.py

Visualisation utility for the two-dimensional Thermal Rotating Shallow Water
(TRSW) model on a periodic Arakawa C-grid.

This script is aligned with the current Python model output discussed in the
translation project:

    NetCDF file: trsw_cgrid_periodic.nc
    coordinates: x, y, x_u, y_v, time
    prognostic fields: u, v, xi, gamma
    diagnostic fields: D, theta_rho, rho
    on-disk field order: (time, y, x)

The numerical model may hold fields internally as (x, y, time); saver.py is
expected to transpose them to the conventional NetCDF order above.

The script deliberately keeps the plotting workflow explicit and close to a
traditional standalone visualisation program. It does not alter the solution.

Examples
--------
Display an animated free-surface plot:

    python visualise.py --mode surface --field xi

Display active-layer thickness as a 3-D surface:

    python visualise.py --mode surface --field D

Display velocity magnitude at scalar-cell centres:

    python visualise.py --mode speed

Display a scalar field as a filled contour animation:

    python visualise.py --mode scalar --field theta_rho

Save an animation (writer inferred from the extension):

    python visualise.py --mode scalar --field gamma --save gamma.gif
    python visualise.py --mode speed --save speed.mp4

Dependencies
------------
    numpy
    matplotlib
    netCDF4

MP4 output additionally requires an available FFmpeg installation. GIF output
uses Matplotlib's Pillow writer.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from netCDF4 import Dataset


# ---------------------------------------------------------------------------
# Fidelity-first configuration: edit these constants for simple script-style
# use, or override them with command-line options.
# ---------------------------------------------------------------------------
NETCDF_FILE = "trsw_cgrid_periodic.nc"
PLOT_MODE = "surface"          # "surface", "speed", or "scalar"
SURFACE_FIELD = "xi"           # normally "xi" or "D"
SCALAR_FIELD = "theta_rho"     # "xi", "gamma", "D", "theta_rho", or "rho"
ANIMATION_INTERVAL_MS = 30
FRAME_STRIDE = 1
COLOUR_MAP = "viridis"
SAVE_ANIMATION: Optional[str] = None
SHOW_PLOT = True
DPI = 150

SUPPORTED_SCALAR_FIELDS = ("xi", "gamma", "D", "theta_rho", "rho")

FIELD_LABELS = {
    "xi": "Free-surface displacement, xi",
    "gamma": "Thermal variable, gamma",
    "D": "Active-layer thickness, D",
    "theta_rho": "Relative density contrast, theta_rho",
    "rho": "Active-layer density, rho",
    "speed": "Horizontal speed",
}


@dataclass
class ModelData:
    """Arrays read from the TRSW NetCDF output."""

    x: np.ndarray
    y: np.ndarray
    time: np.ndarray
    u: Optional[np.ndarray] = None
    v: Optional[np.ndarray] = None
    xi: Optional[np.ndarray] = None
    gamma: Optional[np.ndarray] = None
    D: Optional[np.ndarray] = None
    theta_rho: Optional[np.ndarray] = None
    rho: Optional[np.ndarray] = None
    x_u: Optional[np.ndarray] = None
    y_v: Optional[np.ndarray] = None


def _read_1d(nc: Dataset, name: str, required: bool = True) -> Optional[np.ndarray]:
    """Read one coordinate variable as float64."""
    if name not in nc.variables:
        if required:
            raise KeyError(f"Required NetCDF coordinate {name!r} was not found.")
        return None
    values = np.asarray(nc.variables[name][:], dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"Coordinate {name!r} must be one-dimensional; got {values.shape}.")
    return values


def _read_field(nc: Dataset, name: str, required: bool = False) -> Optional[np.ndarray]:
    """Read a time-dependent field in expected (time, y, x) order."""
    if name not in nc.variables:
        if required:
            available = ", ".join(nc.variables.keys())
            raise KeyError(
                f"Required NetCDF field {name!r} was not found. "
                f"Available variables: {available}"
            )
        return None

    values = np.ma.filled(nc.variables[name][:], np.nan).astype(np.float64, copy=False)
    if values.ndim != 3:
        raise ValueError(
            f"Field {name!r} must have three dimensions (time, y, x); "
            f"got shape {values.shape}."
        )
    return values


def load_model_data(filename: str | Path, mode: str, field: Optional[str]) -> ModelData:
    """Load only the variables needed for the selected visualisation."""
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(
            f"NetCDF output file not found: {path}\n"
            "Run the model first or pass the correct path with --input."
        )

    with Dataset(path, mode="r") as nc:
        x = _read_1d(nc, "x", required=True)
        y = _read_1d(nc, "y", required=True)
        time = _read_1d(nc, "time", required=True)
        x_u = _read_1d(nc, "x_u", required=False)
        y_v = _read_1d(nc, "y_v", required=False)

        kwargs = {
            "u": None,
            "v": None,
            "xi": None,
            "gamma": None,
            "D": None,
            "theta_rho": None,
            "rho": None,
        }

        if mode == "speed":
            kwargs["u"] = _read_field(nc, "u", required=True)
            kwargs["v"] = _read_field(nc, "v", required=True)
        else:
            if field is None:
                raise ValueError("A field is required for surface and scalar modes.")
            kwargs[field] = _read_field(nc, field, required=True)

    data = ModelData(
        x=x,
        y=y,
        time=time,
        x_u=x_u,
        y_v=y_v,
        **kwargs,
    )
    _validate_dimensions(data, mode, field)
    return data


def _validate_dimensions(data: ModelData, mode: str, field: Optional[str]) -> None:
    """Cross-check time and horizontal dimensions before plotting."""
    nt = data.time.size
    nx = data.x.size
    ny = data.y.size

    if nt == 0 or nx == 0 or ny == 0:
        raise ValueError("The time, x, and y coordinates must be non-empty.")

    fields: Sequence[Tuple[str, Optional[np.ndarray]]]
    if mode == "speed":
        fields = (("u", data.u), ("v", data.v))
    else:
        fields = ((str(field), getattr(data, str(field))),)

    for name, values in fields:
        if values is None:
            raise ValueError(f"Field {name!r} was not loaded.")
        if values.shape[0] != nt:
            raise ValueError(
                f"Field {name!r} has {values.shape[0]} time records, "
                f"but coordinate 'time' has {nt}."
            )

    if mode != "speed":
        values = fields[0][1]
        assert values is not None
        if values.shape[1:] != (ny, nx):
            raise ValueError(
                f"Scalar field {field!r} has horizontal shape {values.shape[1:]}; "
                f"expected (ny, nx) = {(ny, nx)}."
            )


def velocity_at_cell_centres(
    u: np.ndarray,
    v: np.ndarray,
    nx: int,
    ny: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate periodic Arakawa C-grid velocities to scalar-cell centres.

    Supported layouts
    -----------------
    u: (time, ny, nx + 1), v: (time, ny + 1, nx)
        Explicit duplicate periodic face. Adjacent faces are averaged.

    u: (time, ny, nx), v: (time, ny, nx)
        One periodic face per scalar cell. The current and next periodic face
        are averaged with ``np.roll``.
    """
    if u.shape[0] != v.shape[0]:
        raise ValueError("u and v must contain the same number of time records.")

    if u.shape[1:] == (ny, nx + 1):
        u_c = 0.5 * (u[:, :, :-1] + u[:, :, 1:])
    elif u.shape[1:] == (ny, nx):
        u_c = 0.5 * (u + np.roll(u, shift=-1, axis=2))
    else:
        raise ValueError(
            f"Unsupported u shape {u.shape}. Expected (time, {ny}, {nx}) "
            f"or (time, {ny}, {nx + 1})."
        )

    if v.shape[1:] == (ny + 1, nx):
        v_c = 0.5 * (v[:, :-1, :] + v[:, 1:, :])
    elif v.shape[1:] == (ny, nx):
        v_c = 0.5 * (v + np.roll(v, shift=-1, axis=1))
    else:
        raise ValueError(
            f"Unsupported v shape {v.shape}. Expected (time, {ny}, {nx}) "
            f"or (time, {ny + 1}, {nx})."
        )

    return u_c, v_c


def _finite_limits(values: np.ndarray) -> Tuple[float, float]:
    """Return stable plotting limits, including for a spatially constant field."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("The selected field contains no finite values.")

    lower = float(np.min(finite))
    upper = float(np.max(finite))
    if np.isclose(lower, upper):
        padding = max(abs(lower) * 1.0e-6, 1.0e-12)
        lower -= padding
        upper += padding
    return lower, upper


def _frame_indices(nt: int, stride: int) -> np.ndarray:
    if stride < 1:
        raise ValueError("frame stride must be at least 1.")
    frames = np.arange(0, nt, stride, dtype=int)
    if frames[-1] != nt - 1:
        frames = np.append(frames, nt - 1)
    return frames


def create_surface_animation(
    data: ModelData,
    field_name: str,
    interval_ms: int,
    frame_stride: int,
    cmap: str,
) -> Tuple[plt.Figure, animation.FuncAnimation]:
    """Create a 3-D surface animation for xi or another scalar field."""
    values = getattr(data, field_name)
    if values is None:
        raise ValueError(f"Field {field_name!r} is unavailable.")

    X, Y = np.meshgrid(data.x, data.y, indexing="xy")
    zmin, zmax = _finite_limits(values)
    frames = _frame_indices(data.time.size, frame_stride)

    fig = plt.figure(figsize=(10.5, 7.5), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")

    def draw(frame_number: int):
        frame = int(frames[frame_number])
        ax.clear()
        surface = ax.plot_surface(
            X,
            Y,
            values[frame],
            cmap=cmap,
            vmin=zmin,
            vmax=zmax,
            linewidth=0,
            antialiased=True,
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel(FIELD_LABELS.get(field_name, field_name))
        ax.set_zlim(zmin, zmax)
        ax.set_title(
            f"{FIELD_LABELS.get(field_name, field_name)}\n"
            f"t = {data.time[frame]:.6g}"
        )
        return (surface,)

    anim = animation.FuncAnimation(
        fig,
        draw,
        frames=len(frames),
        interval=interval_ms,
        blit=False,
        repeat=True,
    )
    return fig, anim


def create_scalar_animation(
    data: ModelData,
    field_name: str,
    interval_ms: int,
    frame_stride: int,
    cmap: str,
) -> Tuple[plt.Figure, animation.FuncAnimation]:
    """Create a filled-contour animation for a cell-centred scalar field."""
    values = getattr(data, field_name)
    if values is None:
        raise ValueError(f"Field {field_name!r} is unavailable.")
    return _create_2d_animation(
        x=data.x,
        y=data.y,
        time=data.time,
        values=values,
        label=FIELD_LABELS.get(field_name, field_name),
        interval_ms=interval_ms,
        frame_stride=frame_stride,
        cmap=cmap,
    )


def create_speed_animation(
    data: ModelData,
    interval_ms: int,
    frame_stride: int,
    cmap: str,
) -> Tuple[plt.Figure, animation.FuncAnimation]:
    """Create velocity-magnitude animation after C-grid interpolation."""
    if data.u is None or data.v is None:
        raise ValueError("Both u and v are required for speed mode.")

    u_c, v_c = velocity_at_cell_centres(
        data.u,
        data.v,
        nx=data.x.size,
        ny=data.y.size,
    )
    speed = np.sqrt(u_c * u_c + v_c * v_c)
    return _create_2d_animation(
        x=data.x,
        y=data.y,
        time=data.time,
        values=speed,
        label=FIELD_LABELS["speed"],
        interval_ms=interval_ms,
        frame_stride=frame_stride,
        cmap=cmap,
    )


def _create_2d_animation(
    x: np.ndarray,
    y: np.ndarray,
    time: np.ndarray,
    values: np.ndarray,
    label: str,
    interval_ms: int,
    frame_stride: int,
    cmap: str,
) -> Tuple[plt.Figure, animation.FuncAnimation]:
    """Shared implementation for scalar and speed animations."""
    vmin, vmax = _finite_limits(values)
    frames = _frame_indices(time.size, frame_stride)

    fig, ax = plt.subplots(figsize=(10.0, 7.0), constrained_layout=True)
    image = ax.imshow(
        values[frames[0]],
        origin="lower",
        extent=(float(x[0]), float(x[-1]), float(y[0]), float(y[-1])),
        interpolation="nearest",
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    colourbar = fig.colorbar(image, ax=ax, pad=0.02)
    colourbar.set_label(label)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    title = ax.set_title(f"{label}\nt = {time[frames[0]]:.6g}")

    def update(frame_number: int):
        frame = int(frames[frame_number])
        image.set_data(values[frame])
        title.set_text(f"{label}\nt = {time[frame]:.6g}")
        return image, title

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=interval_ms,
        blit=False,
        repeat=True,
    )
    return fig, anim


def save_animation(
    anim: animation.FuncAnimation,
    output: str | Path,
    interval_ms: int,
    dpi: int,
) -> None:
    """Save GIF or MP4 animation according to the output extension."""
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fps = max(1, int(round(1000.0 / interval_ms)))

    suffix = output_path.suffix.lower()
    if suffix == ".gif":
        writer = animation.PillowWriter(fps=fps)
    elif suffix == ".mp4":
        if not animation.writers.is_available("ffmpeg"):
            raise RuntimeError(
                "FFmpeg is unavailable. Install FFmpeg or save with a .gif extension."
            )
        writer = animation.FFMpegWriter(fps=fps, bitrate=2400)
    else:
        raise ValueError("Animation output must end in .gif or .mp4.")

    anim.save(str(output_path), writer=writer, dpi=dpi)
    print(f"Saved animation: {output_path}")


def parse_arguments() -> argparse.Namespace:
    """Parse command-line options while retaining editable defaults above."""
    parser = argparse.ArgumentParser(
        description="Visualise periodic C-grid TRSW NetCDF output."
    )
    parser.add_argument("--input", default=NETCDF_FILE, help="input NetCDF file")
    parser.add_argument(
        "--mode",
        choices=("surface", "speed", "scalar"),
        default=PLOT_MODE,
        help="visualisation type",
    )
    parser.add_argument(
        "--field",
        choices=SUPPORTED_SCALAR_FIELDS,
        default=None,
        help="field for surface/scalar mode",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=ANIMATION_INTERVAL_MS,
        help="delay between displayed frames in milliseconds",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=FRAME_STRIDE,
        help="use every Nth saved model time",
    )
    parser.add_argument("--cmap", default=COLOUR_MAP, help="Matplotlib colour map")
    parser.add_argument(
        "--save",
        default=SAVE_ANIMATION,
        help="optional .gif or .mp4 output path",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="do not open an interactive window",
    )
    parser.add_argument("--dpi", type=int, default=DPI, help="saved animation DPI")
    return parser.parse_args()


def main() -> None:
    """Read the model output, construct the requested animation, and show/save it."""
    args = parse_arguments()

    if args.interval <= 0:
        raise ValueError("--interval must be positive.")
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive.")

    if args.mode == "surface":
        field = args.field or SURFACE_FIELD
    elif args.mode == "scalar":
        field = args.field or SCALAR_FIELD
    else:
        field = None

    data = load_model_data(args.input, args.mode, field)

    if args.mode == "surface":
        assert field is not None
        fig, anim = create_surface_animation(
            data,
            field_name=field,
            interval_ms=args.interval,
            frame_stride=args.stride,
            cmap=args.cmap,
        )
    elif args.mode == "speed":
        fig, anim = create_speed_animation(
            data,
            interval_ms=args.interval,
            frame_stride=args.stride,
            cmap=args.cmap,
        )
    else:
        assert field is not None
        fig, anim = create_scalar_animation(
            data,
            field_name=field,
            interval_ms=args.interval,
            frame_stride=args.stride,
            cmap=args.cmap,
        )

    if args.save:
        save_animation(anim, args.save, args.interval, args.dpi)

    if SHOW_PLOT and not args.no_show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
