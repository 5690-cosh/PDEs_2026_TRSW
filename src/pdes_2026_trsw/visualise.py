"""
Visualisation utilities for the bounded solid-wall TRSW model.

This module reads the staggered NetCDF output produced by saver.py.

NetCDF grid layout
------------------
Scalar fields:
    (time, y, x)

u:
    (time, y, x_u)

v:
    (time, y_v, x)

For scalar-centred velocity diagnostics,

    u_c = 0.5 * (u_west + u_east)

    v_c = 0.5 * (v_south + v_north)

No periodic wrapping is used.

Available modes
---------------
scalar
    Animate one scalar-centred field.

speed
    Animate scalar-centred horizontal speed.

forcing
    Animate the principal thickness/buoyancy/vorticity diagnostics.

pvbudget
    Animate the theoretical PV source, diagnosed material PV tendency,
    and PV-budget residual.

timeseries
    Plot saved scalar diagnostic time series.
"""

import argparse

from pathlib import Path

import numpy as np

import matplotlib.pyplot as plt

from matplotlib import animation

from matplotlib.colors import (
    Normalize,
    TwoSlopeNorm,
)

from netCDF4 import Dataset


# =====================================================================
# Defaults
# =====================================================================


DEFAULT_FILE = (
    "trsw_cgrid_solid_wall.nc"
)


SIGNED_FIELDS = {
    "signed_jacobian",
    "relative_vorticity",
    "pv_source",
    "material_pv_tendency",
    "pv_budget_residual",
}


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


FORCING_FIELDS = (
    "misalignment_angle",
    "signed_jacobian",
    "relative_vorticity",
    "potential_vorticity",
)


PV_BUDGET_FIELDS = (
    "pv_source",
    "material_pv_tendency",
    "pv_budget_residual",
)


TIME_SERIES_FIELDS = (
    "signed_jacobian_rms",
    "vorticity_rms",
    "vorticity_max_abs",
    "enstrophy",
    "pv_source_rms",
    "material_pv_tendency_rms",
    "pv_budget_residual_rms",
)


# =====================================================================
# NetCDF helpers
# =====================================================================


def _read_variable(
    dataset,
    name,
):
    """
    Read one NetCDF variable as a floating-point NumPy array.

    Masked values are converted to NaN.
    """

    if name not in dataset.variables:

        raise KeyError(
            f"Variable '{name}' is not present in the NetCDF file."
        )

    return (
        np.ma.filled(
            dataset.variables[
                name
            ][:],
            np.nan,
        )
        .astype(
            float
        )
    )


def load_fields(
    filename,
    names,
):
    """
    Load coordinates, time, and selected variables.

    Parameters
    ----------
    filename
        NetCDF filename.

    names
        Iterable of variable names.

    Returns
    -------
    x, y, time, fields
    """

    filename = Path(
        filename
    )

    if not filename.is_file():

        raise FileNotFoundError(
            filename
        )

    with Dataset(
        filename,
        "r",
    ) as dataset:

        x = (
            _read_variable(
                dataset,
                "x",
            )
        )

        y = (
            _read_variable(
                dataset,
                "y",
            )
        )

        time = (
            _read_variable(
                dataset,
                "time",
            )
        )

        fields = {
            name: (
                _read_variable(
                    dataset,
                    name,
                )
            )
            for name in names
        }

    return (
        x,
        y,
        time,
        fields,
    )


# =====================================================================
# Staggered velocity reconstruction
# =====================================================================


def velocity_at_cell_centres(
    u,
    v,
):
    """
    Interpolate staggered velocity histories to scalar centres.

    Parameters
    ----------
    u
        Shape

            (time, y, x_u)

    v
        Shape

            (time, y_v, x)

    Returns
    -------
    u_center, v_center
        Both have shape

            (time, y, x).

    Notes
    -----
    The interpolation uses adjacent bounded faces only.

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
            "u must have shape (time, y, x_u)."
        )

    if v.ndim != 3:

        raise ValueError(
            "v must have shape (time, y_v, x)."
        )

    if u.shape[0] != v.shape[0]:

        raise ValueError(
            "u and v must contain the same number of time records."
        )

    nx = (
        u.shape[2]
        - 1
    )

    ny = (
        v.shape[1]
        - 1
    )

    if u.shape[1] != ny:

        raise ValueError(
            "u and v have incompatible y dimensions."
        )

    if v.shape[2] != nx:

        raise ValueError(
            "u and v have incompatible x dimensions."
        )


    # -----------------------------------------------------------------
    # u at scalar centres.
    # -----------------------------------------------------------------

    u_center = (
        0.5
        * (
            u[
                :,
                :,
                :-1,
            ]
            + u[
                :,
                :,
                1:,
            ]
        )
    )


    # -----------------------------------------------------------------
    # v at scalar centres.
    # -----------------------------------------------------------------

    v_center = (
        0.5
        * (
            v[
                :,
                :-1,
                :,
            ]
            + v[
                :,
                1:,
                :,
            ]
        )
    )

    return (
        u_center,
        v_center,
    )


# =====================================================================
# Plot scaling
# =====================================================================


def _finite_min_max(
    field,
):
    """
    Return finite minimum and maximum values.
    """

    field = np.asarray(
        field,
        dtype=float,
    )

    finite = field[
        np.isfinite(
            field
        )
    ]

    if finite.size == 0:

        return (
            0.0,
            1.0,
        )

    return (
        float(
            np.min(
                finite
            )
        ),
        float(
            np.max(
                finite
            )
        ),
    )


def _field_norm(
    name,
    field,
    shared_signed_amplitude=None,
):
    """
    Choose a colour normalization and colormap for one field.
    """

    minimum, maximum = (
        _finite_min_max(
            field
        )
    )


    # -----------------------------------------------------------------
    # Misalignment angle.
    # -----------------------------------------------------------------

    if name == "misalignment_angle":

        return (
            Normalize(
                vmin=0.0,
                vmax=np.pi,
            ),
            "viridis",
        )


    # -----------------------------------------------------------------
    # Signed fields.
    # -----------------------------------------------------------------

    if (
        name in SIGNED_FIELDS
        or (
            minimum < 0.0
            and maximum > 0.0
        )
    ):

        if shared_signed_amplitude is None:

            amplitude = max(
                abs(
                    minimum
                ),
                abs(
                    maximum
                ),
                1.0e-14,
            )

        else:

            amplitude = max(
                float(
                    shared_signed_amplitude
                ),
                1.0e-14,
            )

        return (
            TwoSlopeNorm(
                vmin=-amplitude,
                vcenter=0.0,
                vmax=amplitude,
            ),
            "RdBu_r",
        )


    # -----------------------------------------------------------------
    # Unsigned fields.
    # -----------------------------------------------------------------

    if np.isclose(
        minimum,
        maximum,
    ):

        scale = max(
            abs(
                minimum
            ),
            1.0,
        )

        minimum = (
            minimum
            - 1.0e-12
            * scale
        )

        maximum = (
            maximum
            + 1.0e-12
            * scale
        )

    return (
        Normalize(
            vmin=minimum,
            vmax=maximum,
        ),
        "viridis",
    )


# =====================================================================
# Geometry helpers
# =====================================================================


def _scalar_extent(
    x,
    y,
):
    """
    Return the physical basin extent from scalar-centre coordinates.

    Scalar centres lie half a cell inside the physical walls.
    """

    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    if x.size < 2:

        raise ValueError(
            "At least two x coordinates are required."
        )

    if y.size < 2:

        raise ValueError(
            "At least two y coordinates are required."
        )

    dx = (
        x[
            1
        ]
        - x[
            0
        ]
    )

    dy = (
        y[
            1
        ]
        - y[
            0
        ]
    )

    return (
        x[
            0
        ]
        - 0.5
        * dx,
        x[
            -1
        ]
        + 0.5
        * dx,
        y[
            0
        ]
        - 0.5
        * dy,
        y[
            -1
        ]
        + 0.5
        * dy,
    )


def _animation_frames(
    number_of_times,
    stride,
):
    """
    Return animation frame indices while always retaining the final time.
    """

    if stride < 1:

        raise ValueError(
            "stride must be at least 1."
        )

    frames = np.arange(
        0,
        number_of_times,
        stride,
        dtype=int,
    )

    if frames.size == 0:

        frames = np.array(
            [
                0,
            ],
            dtype=int,
        )

    if frames[
        -1
    ] != (
        number_of_times
        - 1
    ):

        frames = np.append(
            frames,
            number_of_times
            - 1,
        )

    return frames


# =====================================================================
# Scalar-panel animation
# =====================================================================


def animate_panels(
    x,
    y,
    time,
    fields,
    names,
    stride=1,
    interval=40,
):
    """
    Animate one or more scalar-centred fields.

    Parameters
    ----------
    x, y
        Scalar-centre coordinates.

    time
        Saved-time coordinate.

    fields
        Dictionary of arrays with shape

            (time, y, x).

    names
        Ordered field names to display.

    stride
        Saved-record stride.

    interval
        Animation interval in milliseconds.

    Returns
    -------
    figure, animation_object
    """

    time = np.asarray(
        time,
        dtype=float,
    )

    names = tuple(
        names
    )

    if len(
        names
    ) == 0:

        raise ValueError(
            "At least one field must be supplied."
        )

    frames = (
        _animation_frames(
            len(
                time
            ),
            stride,
        )
    )

    extent = (
        _scalar_extent(
            x,
            y,
        )
    )


    # -----------------------------------------------------------------
    # Panel layout.
    # -----------------------------------------------------------------

    if len(
        names
    ) == 1:

        number_of_columns = 1

    elif len(
        names
    ) == 4:

        number_of_columns = 2

    else:

        number_of_columns = min(
            3,
            len(
                names
            ),
        )

    number_of_rows = int(
        np.ceil(
            len(
                names
            )
            / number_of_columns
        )
    )

    figure, axes = (
        plt.subplots(
            number_of_rows,
            number_of_columns,
            figsize=(
                5.0
                * number_of_columns,
                4.2
                * number_of_rows,
            ),
            squeeze=False,
            constrained_layout=True,
        )
    )

    axes = axes.ravel()


    # -----------------------------------------------------------------
    # For the PV-budget comparison, use one common signed scale for
    # source and diagnosed material tendency.
    # -----------------------------------------------------------------

    shared_pv_amplitude = None

    if (
        len(
            names
        )
        >= 2
        and names[
            0
        ]
        == "pv_source"
        and names[
            1
        ]
        == "material_pv_tendency"
    ):

        source_min, source_max = (
            _finite_min_max(
                fields[
                    "pv_source"
                ]
            )
        )

        tendency_min, tendency_max = (
            _finite_min_max(
                fields[
                    "material_pv_tendency"
                ]
            )
        )

        shared_pv_amplitude = max(
            abs(
                source_min
            ),
            abs(
                source_max
            ),
            abs(
                tendency_min
            ),
            abs(
                tendency_max
            ),
            1.0e-14,
        )


    # -----------------------------------------------------------------
    # Initial images.
    # -----------------------------------------------------------------

    images = []

    for panel_index, name in enumerate(
        names
    ):

        if name not in fields:

            raise KeyError(
                f"Field '{name}' was not loaded."
            )

        field = np.asarray(
            fields[
                name
            ],
            dtype=float,
        )

        if field.ndim != 3:

            raise ValueError(
                f"Field '{name}' must have shape (time, y, x)."
            )

        if field.shape[
            0
        ] != len(
            time
        ):

            raise ValueError(
                f"Field '{name}' has an incompatible time dimension."
            )

        if (
            shared_pv_amplitude is not None
            and panel_index < 2
        ):

            normalization, colormap = (
                _field_norm(
                    name,
                    field,
                    shared_signed_amplitude=shared_pv_amplitude,
                )
            )

        else:

            normalization, colormap = (
                _field_norm(
                    name,
                    field,
                )
            )

        image = (
            axes[
                panel_index
            ].imshow(
                field[
                    frames[
                        0
                    ]
                ],
                origin="lower",
                extent=extent,
                aspect="equal",
                interpolation="nearest",
                norm=normalization,
                cmap=colormap,
            )
        )

        axes[
            panel_index
        ].set_title(
            name
        )

        axes[
            panel_index
        ].set_xlabel(
            "x"
        )

        axes[
            panel_index
        ].set_ylabel(
            "y"
        )

        figure.colorbar(
            image,
            ax=axes[
                panel_index
            ],
        )

        images.append(
            image
        )


    # -----------------------------------------------------------------
    # Hide unused axes.
    # -----------------------------------------------------------------

    for axis in axes[
        len(
            names
        ):
    ]:

        axis.set_visible(
            False
        )


    # -----------------------------------------------------------------
    # Figure title.
    # -----------------------------------------------------------------

    title = (
        figure.suptitle(
            f"t = {time[frames[0]]:.6g}"
        )
    )


    # -----------------------------------------------------------------
    # Animation update.
    # -----------------------------------------------------------------

    def update(
        animation_index,
    ):

        frame = (
            frames[
                animation_index
            ]
        )

        for image, name in zip(
            images,
            names,
        ):

            image.set_data(
                fields[
                    name
                ][
                    frame
                ]
            )

        title.set_text(
            f"t = {time[frame]:.6g}"
        )

        return (
            tuple(
                images
            )
            + (
                title,
            )
        )


    animation_object = (
        animation.FuncAnimation(
            figure,
            update,
            frames=len(
                frames
            ),
            interval=interval,
            blit=False,
        )
    )

    return (
        figure,
        animation_object,
    )


# =====================================================================
# Diagnostic time-series plot
# =====================================================================


def plot_time_series(
    time,
    fields,
):
    """
    Plot the saved scalar diagnostic time series.
    """

    time = np.asarray(
        time,
        dtype=float,
    )

    figure, axes = (
        plt.subplots(
            3,
            1,
            figsize=(
                10,
                10,
            ),
            sharex=True,
            constrained_layout=True,
        )
    )


    # -----------------------------------------------------------------
    # Thickness-buoyancy and vorticity measures.
    # -----------------------------------------------------------------

    for name in (
        "signed_jacobian_rms",
        "vorticity_rms",
        "vorticity_max_abs",
    ):

        axes[
            0
        ].plot(
            time,
            fields[
                name
            ],
            label=name,
        )

    axes[
        0
    ].set_ylabel(
        "RMS / maximum"
    )


    # -----------------------------------------------------------------
    # PV-budget measures.
    # -----------------------------------------------------------------

    for name in (
        "pv_source_rms",
        "material_pv_tendency_rms",
        "pv_budget_residual_rms",
    ):

        axes[
            1
        ].plot(
            time,
            fields[
                name
            ],
            label=name,
        )

    axes[
        1
    ].set_ylabel(
        "PV diagnostic RMS"
    )


    # -----------------------------------------------------------------
    # Enstrophy.
    # -----------------------------------------------------------------

    axes[
        2
    ].plot(
        time,
        fields[
            "enstrophy"
        ],
        label="enstrophy",
    )

    axes[
        2
    ].set_ylabel(
        "enstrophy"
    )

    axes[
        2
    ].set_xlabel(
        "time"
    )


    # -----------------------------------------------------------------
    # Shared styling.
    # -----------------------------------------------------------------

    for axis in axes:

        axis.grid(
            alpha=0.3
        )

        axis.legend()

    return figure


# =====================================================================
# Command-line interface
# =====================================================================


def parse_args():
    """
    Parse command-line arguments.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Visualise bounded solid-wall TRSW NetCDF output."
        )
    )

    parser.add_argument(
        "--input",
        default=DEFAULT_FILE,
        help=(
            "Input NetCDF file. "
            f"Default: {DEFAULT_FILE}"
        ),
    )

    parser.add_argument(
        "--mode",
        choices=(
            "scalar",
            "speed",
            "forcing",
            "pvbudget",
            "timeseries",
        ),
        default="scalar",
        help="Visualisation mode.",
    )

    parser.add_argument(
        "--field",
        choices=SCALAR_FIELDS,
        default="xi",
        help=(
            "Scalar field used when --mode scalar is selected."
        ),
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help=(
            "Animation saved-record stride."
        ),
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=40,
        help=(
            "Animation frame interval in milliseconds."
        ),
    )

    parser.add_argument(
        "--save",
        default=None,
        help=(
            "Optional output filename. "
            "Animations are saved as GIF files; "
            "time-series plots are saved as static figures."
        ),
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help=(
            "Do not open an interactive plotting window."
        ),
    )

    return parser.parse_args()


# =====================================================================
# Main visualisation driver
# =====================================================================


def main():
    """
    Run the requested visualisation mode.
    """

    args = (
        parse_args()
    )

    input_path = Path(
        args.input
    )

    if not input_path.is_file():

        raise FileNotFoundError(
            input_path
        )


    # -----------------------------------------------------------------
    # Time-series mode.
    # -----------------------------------------------------------------

    if args.mode == "timeseries":

        (
            x,
            y,
            time,
            fields,
        ) = (
            load_fields(
                input_path,
                TIME_SERIES_FIELDS,
            )
        )

        figure = (
            plot_time_series(
                time,
                fields,
            )
        )

        animation_object = None


    # -----------------------------------------------------------------
    # Velocity-magnitude mode.
    # -----------------------------------------------------------------

    elif args.mode == "speed":

        (
            x,
            y,
            time,
            velocity_fields,
        ) = (
            load_fields(
                input_path,
                (
                    "u",
                    "v",
                ),
            )
        )

        (
            u_center,
            v_center,
        ) = (
            velocity_at_cell_centres(
                velocity_fields[
                    "u"
                ],
                velocity_fields[
                    "v"
                ],
            )
        )

        speed = np.hypot(
            u_center,
            v_center,
        )

        fields = {
            "speed": speed,
        }

        (
            figure,
            animation_object,
        ) = (
            animate_panels(
                x,
                y,
                time,
                fields,
                (
                    "speed",
                ),
                stride=args.stride,
                interval=args.interval,
            )
        )


    # -----------------------------------------------------------------
    # Forcing / interaction diagnostics.
    # -----------------------------------------------------------------

    elif args.mode == "forcing":

        (
            x,
            y,
            time,
            fields,
        ) = (
            load_fields(
                input_path,
                FORCING_FIELDS,
            )
        )

        (
            figure,
            animation_object,
        ) = (
            animate_panels(
                x,
                y,
                time,
                fields,
                FORCING_FIELDS,
                stride=args.stride,
                interval=args.interval,
            )
        )


    # -----------------------------------------------------------------
    # PV-budget diagnostics.
    # -----------------------------------------------------------------

    elif args.mode == "pvbudget":

        (
            x,
            y,
            time,
            fields,
        ) = (
            load_fields(
                input_path,
                PV_BUDGET_FIELDS,
            )
        )

        (
            figure,
            animation_object,
        ) = (
            animate_panels(
                x,
                y,
                time,
                fields,
                PV_BUDGET_FIELDS,
                stride=args.stride,
                interval=args.interval,
            )
        )


    # -----------------------------------------------------------------
    # Single scalar field.
    # -----------------------------------------------------------------

    else:

        (
            x,
            y,
            time,
            fields,
        ) = (
            load_fields(
                input_path,
                (
                    args.field,
                ),
            )
        )

        (
            figure,
            animation_object,
        ) = (
            animate_panels(
                x,
                y,
                time,
                fields,
                (
                    args.field,
                ),
                stride=args.stride,
                interval=args.interval,
            )
        )


    # -----------------------------------------------------------------
    # Optional file output.
    # -----------------------------------------------------------------

    if args.save is not None:

        output_path = Path(
            args.save
        )

        if animation_object is None:

            figure.savefig(
                output_path,
                dpi=150,
            )

        else:

            frames_per_second = max(
                1,
                round(
                    1000
                    / args.interval
                ),
            )

            animation_object.save(
                output_path,
                writer=animation.PillowWriter(
                    fps=frames_per_second
                ),
            )


    # -----------------------------------------------------------------
    # Interactive display.
    # -----------------------------------------------------------------

    if args.no_show:

        plt.close(
            figure
        )

    else:

        plt.show()


# =====================================================================
# Script entry point
# =====================================================================


if __name__ == "__main__":

    main()


