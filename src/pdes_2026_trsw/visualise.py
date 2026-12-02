"""Visualise solid-wall TRSW NetCDF output.

Available modes:

    surface
    scalar
    speed
    forcing
    pvbudget
    timeseries

The visualisation routines are adapted to the bounded Arakawa C-grid.

Velocity fields are centred using adjacent physical C-grid faces:

    u_c = 0.5 * (u_left + u_right)

    v_c = 0.5 * (v_bottom + v_top)

No periodic wrapping is used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import Normalize, TwoSlopeNorm

import numpy as np
from netCDF4 import Dataset


# ---------------------------------------------------------------------
# Default NetCDF file.
# ---------------------------------------------------------------------

DEFAULT_FILE = "trsw_cgrid_solid_wall.nc"


# ---------------------------------------------------------------------
# Signed diagnostic fields.
# ---------------------------------------------------------------------

SIGNED = {
    "signed_jacobian",
    "relative_vorticity",
    "pv_source",
    "material_pv_tendency",
    "pv_budget_residual",
}


# ---------------------------------------------------------------------
# Scalar-centred fields available for direct plotting.
# ---------------------------------------------------------------------

SCALAR_FIELDS = (
    "xi",
    "gamma",
    "D",
    "theta",
    "theta_rho",
    "rho",
    "misalignment_angle",
    "signed_jacobian",
    "relative_vorticity",
    "total_vorticity",
    "potential_vorticity",
    "pv_source",
    "material_pv_tendency",
    "pv_budget_residual",
)


# ---------------------------------------------------------------------
# Four-panel forcing-response diagnostic view.
# ---------------------------------------------------------------------

FORCING_FIELDS = (
    "misalignment_angle",
    "signed_jacobian",
    "relative_vorticity",
    "potential_vorticity",
)


# ---------------------------------------------------------------------
# Three-panel PV-budget view.
# ---------------------------------------------------------------------

PVBUDGET_FIELDS = (
    "pv_source",
    "material_pv_tendency",
    "pv_budget_residual",
)


# ---------------------------------------------------------------------
# Scalar time-series diagnostics.
# ---------------------------------------------------------------------

SERIES_FIELDS = (
    "signed_jacobian_rms",
    "vorticity_rms",
    "vorticity_max_abs",
    "enstrophy",
    "pv_source_rms",
    "material_pv_tendency_rms",
    "pv_budget_residual_rms",
)


def _read(nc, name):
    """Read one NetCDF variable as a floating-point NumPy array."""

    if name not in nc.variables:
        raise KeyError(
            f"{name!r} not found in NetCDF file"
        )

    return np.ma.filled(
        nc.variables[name][:],
        np.nan,
    ).astype(float)


def load(filename, names):
    """Load scalar coordinates, time, and selected variables."""

    with Dataset(filename) as nc:

        x = _read(nc, "x")
        y = _read(nc, "y")
        time = _read(nc, "time")

        values = {
            name: _read(nc, name)
            for name in names
        }

    return x, y, time, values


def velocity_at_cell_centres(u, v):
    """Interpolate bounded C-grid velocity to scalar centres.

    NetCDF velocity ordering is

        u : (time, y, x_u)

        v : (time, y_v, x)

    so

        u_c = 0.5 * (u_left + u_right)

    and

        v_c = 0.5 * (v_bottom + v_top).

    No periodic wrapping is used.
    """

    u = np.asarray(
        u,
        dtype=float,
    )

    v = np.asarray(
        v,
        dtype=float,
    )

    if u.ndim != 3:
        raise ValueError(
            "u must have shape "
            "(time, y, x_u)"
        )

    if v.ndim != 3:
        raise ValueError(
            "v must have shape "
            "(time, y_v, x)"
        )

    u_center = 0.5 * (
        u[:, :, :-1]
        + u[:, :, 1:]
    )

    v_center = 0.5 * (
        v[:, :-1, :]
        + v[:, 1:, :]
    )

    if u_center.shape != v_center.shape:
        raise ValueError(
            "centred u and v arrays "
            "have incompatible shapes"
        )

    return u_center, v_center


def finite_limits(array):
    """Return finite minimum and maximum values."""

    array = np.asarray(
        array,
        dtype=float,
    )

    finite = array[
        np.isfinite(array)
    ]

    if finite.size == 0:
        raise ValueError(
            "field contains no finite values"
        )

    lower = float(
        finite.min()
    )

    upper = float(
        finite.max()
    )

    if np.isclose(
        lower,
        upper,
    ):
        padding = max(
            abs(lower) * 1.0e-6,
            1.0e-12,
        )

        lower -= padding
        upper += padding

    return lower, upper


def norm_for(
    name,
    array,
    shared=None,
):
    """Choose colour normalization and colour map for a field."""

    # -------------------------------------------------------------
    # Misalignment angle:
    #
    #     0 <= alpha <= pi.
    # -------------------------------------------------------------

    if name == "misalignment_angle":

        return (
            Normalize(
                vmin=0.0,
                vmax=np.pi,
            ),
            "viridis",
        )

    lower, upper = finite_limits(
        array
    )

    # -------------------------------------------------------------
    # Signed fields use a zero-centred diverging colour map.
    # -------------------------------------------------------------

    if (
        name in SIGNED
        or (
            lower < 0.0 < upper
        )
    ):

        if shared is None:

            amplitude = max(
                abs(lower),
                abs(upper),
            )

        else:

            amplitude = float(
                shared
            )

        amplitude = max(
            amplitude,
            1.0e-12,
        )

        return (
            TwoSlopeNorm(
                vmin=-amplitude,
                vcenter=0.0,
                vmax=amplitude,
            ),
            "RdBu_r",
        )

    # -------------------------------------------------------------
    # Unsigned field.
    # -------------------------------------------------------------

    return (
        Normalize(
            vmin=lower,
            vmax=upper,
        ),
        "viridis",
    )


def frame_indices(
    nt,
    stride,
):
    """Return animation frame indices.

    The final stored model state is always included.
    """

    if nt < 1:
        raise ValueError(
            "at least one time record "
            "is required"
        )

    if stride < 1:
        raise ValueError(
            "--stride must be at least 1"
        )

    indices = np.arange(
        0,
        nt,
        stride,
        dtype=int,
    )

    if indices[-1] != nt - 1:

        indices = np.append(
            indices,
            nt - 1,
        )

    return indices


def scalar_extent(x, y):
    """Return the physical plotting extent from scalar-centre coordinates."""

    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    if x.size < 2 or y.size < 2:
        raise ValueError(
            "at least two scalar coordinates "
            "are required"
        )

    dx = x[1] - x[0]
    dy = y[1] - y[0]

    return (
        x[0] - 0.5 * dx,
        x[-1] + 0.5 * dx,
        y[0] - 0.5 * dy,
        y[-1] + 0.5 * dy,
    )


def animate_panels(
    x,
    y,
    time,
    arrays,
    names,
    stride,
    interval,
):
    """Create a multi-panel scalar-field animation."""

    frames = frame_indices(
        len(time),
        stride,
    )

    number_of_fields = len(
        names
    )

    if number_of_fields == 4:
        number_of_columns = 2
    else:
        number_of_columns = number_of_fields

    number_of_rows = int(
        np.ceil(
            number_of_fields
            / number_of_columns
        )
    )

    figure, axes = plt.subplots(
        number_of_rows,
        number_of_columns,
        figsize=(
            5.2 * number_of_columns,
            4.3 * number_of_rows,
        ),
        squeeze=False,
        constrained_layout=True,
    )

    axes = axes.ravel()

    # -------------------------------------------------------------
    # For the first two PV-budget panels, use the same symmetric
    # colour scale so that the theoretical source and diagnosed
    # material tendency can be compared directly.
    # -------------------------------------------------------------

    shared = None

    if (
        len(names) >= 2
        and tuple(names[:2])
        == (
            "pv_source",
            "material_pv_tendency",
        )
    ):

        shared = max(
            float(
                np.nanmax(
                    np.abs(
                        arrays[
                            names[0]
                        ]
                    )
                )
            ),
            float(
                np.nanmax(
                    np.abs(
                        arrays[
                            names[1]
                        ]
                    )
                )
            ),
        )

    extent = scalar_extent(
        x,
        y,
    )

    images = []

    # -------------------------------------------------------------
    # Create initial panels.
    # -------------------------------------------------------------

    for panel, name in enumerate(
        names
    ):

        if (
            shared is not None
            and panel < 2
        ):

            normalization, colour_map = norm_for(
                name,
                arrays[name],
                shared=shared,
            )

        else:

            normalization, colour_map = norm_for(
                name,
                arrays[name],
            )

        image = axes[
            panel
        ].imshow(
            arrays[
                name
            ][
                frames[0]
            ],
            origin="lower",
            extent=extent,
            aspect="equal",
            cmap=colour_map,
            norm=normalization,
        )

        axes[
            panel
        ].set_title(
            name
        )

        axes[
            panel
        ].set_xlabel(
            "x"
        )

        axes[
            panel
        ].set_ylabel(
            "y"
        )

        colour_bar = figure.colorbar(
            image,
            ax=axes[
                panel
            ],
            pad=0.02,
        )

        if name == "misalignment_angle":

            colour_bar.set_ticks(
                [
                    0.0,
                    np.pi / 2.0,
                    np.pi,
                ]
            )

            colour_bar.set_ticklabels(
                [
                    "0",
                    "pi/2",
                    "pi",
                ]
            )

        images.append(
            image
        )

    # -------------------------------------------------------------
    # Hide unused axes.
    # -------------------------------------------------------------

    for axis in axes[
        number_of_fields:
    ]:

        axis.set_visible(
            False
        )

    title = figure.suptitle(
        f"t = {time[frames[0]]:.6g}"
    )

    # -------------------------------------------------------------
    # Animation update.
    # -------------------------------------------------------------

    def update(frame_number):

        frame = int(
            frames[
                frame_number
            ]
        )

        for image, name in zip(
            images,
            names,
        ):

            image.set_data(
                arrays[
                    name
                ][
                    frame
                ]
            )

        title.set_text(
            f"t = {time[frame]:.6g}"
        )

        return (
            tuple(images)
            + (
                title,
            )
        )

    animation_object = animation.FuncAnimation(
        figure,
        update,
        frames=len(frames),
        interval=interval,
        blit=False,
    )

    return (
        figure,
        animation_object,
    )


def surface_animation(
    x,
    y,
    time,
    array,
    name,
    stride,
    interval,
):
    """Create a three-dimensional surface animation."""

    frames = frame_indices(
        len(time),
        stride,
    )

    lower, upper = finite_limits(
        array
    )

    X, Y = np.meshgrid(
        x,
        y,
        indexing="xy",
    )

    figure = plt.figure(
        figsize=(
            10,
            7,
        )
    )

    axis = figure.add_subplot(
        111,
        projection="3d",
    )

    def draw(frame_number):

        frame = int(
            frames[
                frame_number
            ]
        )

        axis.clear()

        surface = axis.plot_surface(
            X,
            Y,
            array[
                frame
            ],
            cmap="viridis",
            vmin=lower,
            vmax=upper,
            linewidth=0,
        )

        axis.set_xlabel(
            "x"
        )

        axis.set_ylabel(
            "y"
        )

        axis.set_zlabel(
            name
        )

        axis.set_zlim(
            lower,
            upper,
        )

        axis.set_title(
            f"{name}; "
            f"t = {time[frame]:.6g}"
        )

        return (
            surface,
        )

    animation_object = animation.FuncAnimation(
        figure,
        draw,
        frames=len(frames),
        interval=interval,
        blit=False,
    )

    return (
        figure,
        animation_object,
    )


def timeseries_figure(
    time,
    values,
):
    """Create scalar diagnostic time-series plots."""

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(
            10,
            10,
        ),
        sharex=True,
        constrained_layout=True,
    )

    # -------------------------------------------------------------
    # Thickness-buoyancy and PV-budget measures.
    # -------------------------------------------------------------

    for name in (
        "signed_jacobian_rms",
        "pv_source_rms",
        "material_pv_tendency_rms",
        "pv_budget_residual_rms",
    ):

        axes[0].plot(
            time,
            values[
                name
            ],
            label=name,
        )

    axes[0].set_ylabel(
        "RMS"
    )

    # -------------------------------------------------------------
    # Vorticity measures.
    # -------------------------------------------------------------

    for name in (
        "vorticity_rms",
        "vorticity_max_abs",
    ):

        axes[1].plot(
            time,
            values[
                name
            ],
            label=name,
        )

    axes[1].set_ylabel(
        "vorticity"
    )

    # -------------------------------------------------------------
    # Enstrophy.
    # -------------------------------------------------------------

    axes[2].plot(
        time,
        values[
            "enstrophy"
        ],
        label="enstrophy",
    )

    axes[2].set_ylabel(
        "enstrophy"
    )

    axes[2].set_xlabel(
        "time"
    )

    # -------------------------------------------------------------
    # Common formatting.
    # -------------------------------------------------------------

    for axis in axes:

        axis.grid(
            True,
            alpha=0.3,
        )

        axis.legend()

    return figure


def save_animation(
    animation_object,
    output,
    interval,
    dpi,
):
    """Save an animation as GIF or MP4."""

    suffix = Path(
        output
    ).suffix.lower()

    frames_per_second = max(
        1,
        round(
            1000
            / interval
        ),
    )

    if suffix == ".gif":

        writer = animation.PillowWriter(
            fps=frames_per_second
        )

    elif suffix == ".mp4":

        writer = animation.FFMpegWriter(
            fps=frames_per_second,
            bitrate=2400,
        )

    else:

        raise ValueError(
            "animation output must "
            "use .gif or .mp4"
        )

    animation_object.save(
        output,
        writer=writer,
        dpi=dpi,
    )


def parse_args():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Visualise solid-wall "
            "TRSW NetCDF output."
        )
    )

    parser.add_argument(
        "--input",
        default=DEFAULT_FILE,
        help="input NetCDF file",
    )

    parser.add_argument(
        "--mode",
        choices=(
            "surface",
            "scalar",
            "speed",
            "forcing",
            "pvbudget",
            "timeseries",
        ),
        default="surface",
    )

    parser.add_argument(
        "--field",
        choices=SCALAR_FIELDS,
        default="xi",
        help=(
            "scalar field used by "
            "surface/scalar modes"
        ),
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="animation frame stride",
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=40,
        help=(
            "animation interval "
            "in milliseconds"
        ),
    )

    parser.add_argument(
        "--save",
        help=(
            "optional output filename "
            "(.gif, .mp4, or image for "
            "timeseries mode)"
        ),
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help=(
            "do not open an interactive "
            "plot window"
        ),
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
    )

    return parser.parse_args()


def main():
    """Command-line visualisation entry point."""

    arguments = parse_args()

    input_path = Path(
        arguments.input
    )

    if not input_path.is_file():

        raise FileNotFoundError(
            arguments.input
        )

    # =============================================================
    # Scalar diagnostic time series.
    # =============================================================

    if arguments.mode == "timeseries":

        (
            _,
            _,
            time,
            values,
        ) = load(
            arguments.input,
            SERIES_FIELDS,
        )

        figure = timeseries_figure(
            time,
            values,
        )

        if arguments.save:

            figure.savefig(
                arguments.save,
                dpi=arguments.dpi,
            )

        if not arguments.no_show:

            plt.show()

        else:

            plt.close(
                figure
            )

        return

    # =============================================================
    # Cell-centred speed.
    # =============================================================

    if arguments.mode == "speed":

        (
            x,
            y,
            time,
            values,
        ) = load(
            arguments.input,
            (
                "u",
                "v",
            ),
        )

        (
            u_center,
            v_center,
        ) = velocity_at_cell_centres(
            values[
                "u"
            ],
            values[
                "v"
            ],
        )

        arrays = {
            "speed": np.hypot(
                u_center,
                v_center,
            )
        }

        names = (
            "speed",
        )

    # =============================================================
    # Forcing-response diagnostic panels.
    # =============================================================

    elif arguments.mode == "forcing":

        (
            x,
            y,
            time,
            arrays,
        ) = load(
            arguments.input,
            FORCING_FIELDS,
        )

        names = FORCING_FIELDS

    # =============================================================
    # PV-budget diagnostic panels.
    # =============================================================

    elif arguments.mode == "pvbudget":

        (
            x,
            y,
            time,
            arrays,
        ) = load(
            arguments.input,
            PVBUDGET_FIELDS,
        )

        names = PVBUDGET_FIELDS

    # =============================================================
    # Single scalar field.
    # =============================================================

    else:

        (
            x,
            y,
            time,
            arrays,
        ) = load(
            arguments.input,
            (
                arguments.field,
            ),
        )

        names = (
            arguments.field,
        )

    # =============================================================
    # Construct requested animation.
    # =============================================================

    if arguments.mode == "surface":

        (
            figure,
            animation_object,
        ) = surface_animation(
            x,
            y,
            time,
            arrays[
                arguments.field
            ],
            arguments.field,
            arguments.stride,
            arguments.interval,
        )

    else:

        (
            figure,
            animation_object,
        ) = animate_panels(
            x,
            y,
            time,
            arrays,
            names,
            arguments.stride,
            arguments.interval,
        )

    # =============================================================
    # Optional animation export.
    # =============================================================

    if arguments.save:

        save_animation(
            animation_object,
            arguments.save,
            arguments.interval,
            arguments.dpi,
        )

    # =============================================================
    # Interactive display.
    # =============================================================

    if not arguments.no_show:

        plt.show()

    else:

        plt.close(
            figure
        )


if __name__ == "__main__":
    main()