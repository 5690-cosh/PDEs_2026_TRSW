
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

    u_c =
        0.5 * (
            u_west
            + u_east
        )

    v_c =
        0.5 * (
            v_south
            + v_north
        )

Only adjacent bounded C-grid faces are used.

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
    Plot the saved scalar diagnostic time series, including energy.

surface
    Animate a standalone 3-D surface.

    Allowed fields:

        xi
        D
        theta

jacobian
    Animate the signed thickness-buoyancy Jacobian using a symmetric,
    zero-centred diverging colour scale.

quiver
    Animate scalar-centred velocity vectors over a selectable
    scalar background.

    Allowed backgrounds:

        xi
        D
        relative_vorticity

energy
    Plot the frozen-design kinetic, thermal/potential, and total-energy
    time series.
"""

from __future__ import annotations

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


# =====================================================================
# Field groups
# =====================================================================


SURFACE_FIELDS = (
    "xi",
    "D",
    "theta",
)


QUIVER_FIELDS = (
    "xi",
    "D",
    "relative_vorticity",
)


SIGNED_FIELDS = {
    "signed_jacobian",
    "relative_vorticity",
    "pv_source",
    "material_pv_tendency",
    "pv_budget_residual",
    "D_x",
    "D_y",
    "theta_x",
    "theta_y",
}


SCALAR_FIELDS = (
    "xi",
    "gamma",
    "D",
    "theta",
    "theta_rho",
    "rho",
    "D_x",
    "D_y",
    "grad_D_magnitude",
    "theta_x",
    "theta_y",
    "grad_theta_magnitude",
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

PV_TENDENCY_TIME_SERIES_FIELDS = (
    "pv_source_rms",
    "material_pv_tendency_rms",
)


TIME_SERIES_FIELDS = (
    "signed_jacobian_rms",
    "vorticity_rms",
    "vorticity_max_abs",
    "enstrophy",
    "circulation_positive",
    "circulation_negative",
    "circulation_net",
    "pv_source_rms",
    "material_pv_tendency_rms",
    "pv_budget_residual_rms",
    "energy_kinetic",
    "energy_thermal",
    "energy_total",
)


ENERGY_FIELDS = (
    "energy_kinetic",
    "energy_thermal",
    "energy_total",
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
    Load scalar coordinates, time, and selected variables.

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
    Only adjacent bounded faces are used.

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

    if u.shape[
        0
    ] != v.shape[
        0
    ]:

        raise ValueError(
            "u and v must contain the same number of time records."
        )

    nx = (
        u.shape[
            2
        ]
        - 1
    )

    ny = (
        v.shape[
            1
        ]
        - 1
    )

    if u.shape[
        1
    ] != ny:

        raise ValueError(
            "u and v have incompatible y dimensions."
        )

    if v.shape[
        2
    ] != nx:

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
# Mode validation
# =====================================================================


def validate_surface_field(
    name,
):
    """
    Validate a field requested for 3-D surface plotting.
    """

    if name not in SURFACE_FIELDS:

        raise ValueError(
            "surface mode requires one of "
            f"{SURFACE_FIELDS}; got '{name}'."
        )

    return name


def validate_quiver_field(
    name,
):
    """
    Validate a field requested as a quiver background.
    """

    if name not in QUIVER_FIELDS:

        raise ValueError(
            "quiver mode requires one of "
            f"{QUIVER_FIELDS}; got '{name}'."
        )

    return name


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

        raise ValueError(
            "The requested field contains no finite values."
        )

    minimum = float(
        np.min(
            finite
        )
    )

    maximum = float(
        np.max(
            finite
        )
    )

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

        padding = (
            1.0e-12
            * scale
        )

        minimum = (
            minimum
            - padding
        )

        maximum = (
            maximum
            + padding
        )

    return (
        minimum,
        maximum,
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

        colorbar = (
            figure.colorbar(
                image,
                ax=axes[
                    panel_index
                ],
            )
        )

        if name == "misalignment_angle":

            colorbar.set_ticks(
                [
                    0.0,
                    0.5
                    * np.pi,
                    np.pi,
                ]
            )

            colorbar.set_ticklabels(
                [
                    "0",
                    "pi/2",
                    "pi",
                ]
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
# Standalone 3-D surface animation
# =====================================================================


def surface_animation(
    x,
    y,
    time,
    field,
    name,
    stride=1,
    interval=40,
):
    """
    Animate a standalone 3-D surface.

    Allowed fields are

        xi
        D
        theta.

    The vertical and colour limits are fixed over the complete saved
    history so that apparent amplitude changes are not caused by
    frame-by-frame rescaling.
    """

    validate_surface_field(
        name
    )

    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    time = np.asarray(
        time,
        dtype=float,
    )

    field = np.asarray(
        field,
        dtype=float,
    )

    if field.ndim != 3:

        raise ValueError(
            "A surface field must have shape (time, y, x)."
        )

    if field.shape != (
        len(
            time
        ),
        len(
            y
        ),
        len(
            x
        ),
    ):

        raise ValueError(
            "The surface field dimensions are incompatible "
            "with x, y, and time."
        )

    frames = (
        _animation_frames(
            len(
                time
            ),
            stride,
        )
    )

    minimum, maximum = (
        _finite_min_max(
            field
        )
    )

    X, Y = (
        np.meshgrid(
            x,
            y,
            indexing="xy",
        )
    )

    figure = (
        plt.figure(
            figsize=(
                10,
                7,
            )
        )
    )

    axis = (
        figure.add_subplot(
            111,
            projection="3d",
        )
    )


    # -----------------------------------------------------------------
    # Draw one frame.
    # -----------------------------------------------------------------

    def draw(
        animation_index,
    ):

        frame = (
            frames[
                animation_index
            ]
        )

        axis.clear()

        surface = (
            axis.plot_surface(
                X,
                Y,
                field[
                    frame
                ],
                cmap="viridis",
                vmin=minimum,
                vmax=maximum,
                linewidth=0.0,
                antialiased=True,
            )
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
            minimum,
            maximum,
        )

        axis.set_title(
            f"{name}; t = {time[frame]:.6g}"
        )

        return (
            surface,
        )


    animation_object = (
        animation.FuncAnimation(
            figure,
            draw,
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
# Circulation / quiver animation
# =====================================================================


def quiver_animation(
    x,
    y,
    time,
    background,
    u,
    v,
    field_name,
    stride=1,
    arrow_stride=4,
    interval=40,
):
    """
    Animate scalar-centred velocity vectors over a scalar background.

    Allowed background fields are

        xi
        D
        relative_vorticity.

    Velocity arrows use scalar-centred velocities obtained only from
    adjacent bounded C-grid faces.
    """

    validate_quiver_field(
        field_name
    )

    if arrow_stride < 1:

        raise ValueError(
            "arrow_stride must be at least 1."
        )

    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    time = np.asarray(
        time,
        dtype=float,
    )

    background = np.asarray(
        background,
        dtype=float,
    )

    u_center, v_center = (
        velocity_at_cell_centres(
            u,
            v,
        )
    )

    if background.shape != u_center.shape:

        raise ValueError(
            "The quiver background and centred velocities "
            "have incompatible shapes."
        )

    if v_center.shape != u_center.shape:

        raise ValueError(
            "The centred velocity components have incompatible shapes."
        )

    frames = (
        _animation_frames(
            len(
                time
            ),
            stride,
        )
    )

    normalization, colormap = (
        _field_norm(
            field_name,
            background,
        )
    )

    extent = (
        _scalar_extent(
            x,
            y,
        )
    )

    X, Y = (
        np.meshgrid(
            x,
            y,
            indexing="xy",
        )
    )

    arrow_slice = (
        slice(
            None,
            None,
            arrow_stride,
        ),
        slice(
            None,
            None,
            arrow_stride,
        ),
    )

    figure, axis = (
        plt.subplots(
            figsize=(
                8,
                7,
            ),
            constrained_layout=True,
        )
    )

    image = (
        axis.imshow(
            background[
                frames[
                    0
                ]
            ],
            origin="lower",
            extent=extent,
            aspect="equal",
            interpolation="nearest",
            cmap=colormap,
            norm=normalization,
        )
    )

    quiver = (
        axis.quiver(
            X[
                arrow_slice
            ],
            Y[
                arrow_slice
            ],
            u_center[
                frames[
                    0
                ]
            ][
                arrow_slice
            ],
            v_center[
                frames[
                    0
                ]
            ][
                arrow_slice
            ],
            color="black",
        )
    )

    axis.set_xlabel(
        "x"
    )

    axis.set_ylabel(
        "y"
    )

    axis.set_title(
        (
            f"{field_name}; "
            f"t = {time[frames[0]]:.6g}"
        )
    )

    figure.colorbar(
        image,
        ax=axis,
        pad=0.02,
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

        image.set_data(
            background[
                frame
            ]
        )

        quiver.set_UVC(
            u_center[
                frame
            ][
                arrow_slice
            ],
            v_center[
                frame
            ][
                arrow_slice
            ],
        )

        axis.set_title(
            (
                f"{field_name}; "
                f"t = {time[frame]:.6g}"
            )
        )

        return (
            image,
            quiver,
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
# Energy time-series figure
# =====================================================================


def energy_figure(
    time,
    fields,
):
    """
    Plot the frozen-design energy decomposition.

    Curves
    ------
    energy_kinetic

    energy_thermal

    energy_total
    """

    time = np.asarray(
        time,
        dtype=float,
    )

    figure, axis = (
        plt.subplots(
            figsize=(
                10,
                5.5,
            ),
            constrained_layout=True,
        )
    )

    axis.plot(
        time,
        fields[
            "energy_kinetic"
        ],
        label="kinetic",
    )

    axis.plot(
        time,
        fields[
            "energy_thermal"
        ],
        label="thermal/potential",
    )

    axis.plot(
        time,
        fields[
            "energy_total"
        ],
        label="total",
        linewidth=2.0,
    )

    axis.set_xlabel(
        "time"
    )

    axis.set_ylabel(
        "energy"
    )

    axis.set_title(
        "Frozen-design energy diagnostic"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return figure


# =====================================================================
# PV-source / material-PV-tendency time series
# =====================================================================

def plot_pv_tendency_time_series(time, fields):
    """Plot PV-source RMS and material-PV-tendency RMS over the full run."""
    figure, axis = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    axis.plot(time, fields["pv_source_rms"], label="PV source RMS", linewidth=1.8)
    axis.plot(time, fields["material_pv_tendency_rms"], label="Material PV tendency RMS", linewidth=1.8)
    axis.set_xlabel("time"); axis.set_ylabel("RMS magnitude")
    axis.set_title("PV source and material PV tendency")
    axis.grid(alpha=0.3); axis.legend()
    return figure


# =====================================================================
# Complete diagnostic time-series figure
# =====================================================================


def plot_time_series(
    time,
    fields,
):
    """
    Plot the saved scalar diagnostic time series.

    The fourth panel shows the frozen signed circulation components,
    and the fifth panel contains the frozen-design energy decomposition.
    """

    time = np.asarray(
        time,
        dtype=float,
    )

    figure, axes = (
        plt.subplots(
            5,
            1,
            figsize=(
                10,
                16,
            ),
            sharex=True,
            constrained_layout=True,
        )
    )


    # -----------------------------------------------------------------
    # Thickness-buoyancy / PV measures.
    # -----------------------------------------------------------------

    for name in (
        "signed_jacobian_rms",
        "pv_source_rms",
        "material_pv_tendency_rms",
        "pv_budget_residual_rms",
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
        "PV metrics"
    )


    # -----------------------------------------------------------------
    # Vorticity measures.
    # -----------------------------------------------------------------

    for name in (
        "vorticity_rms",
        "vorticity_max_abs",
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
        "vorticity"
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


    # -----------------------------------------------------------------
    # Frozen signed circulation components.
    # -----------------------------------------------------------------

    for name, label in (
        ("circulation_positive", r"$\Gamma_+$"),
        ("circulation_negative", r"$\Gamma_-$"),
        ("circulation_net", r"$\Gamma_{\mathrm{net}}$"),
    ):
        axes[3].plot(
            time,
            fields[name],
            label=label,
        )

    axes[3].axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    axes[3].set_ylabel("circulation")


    # -----------------------------------------------------------------
    # Energy.
    # -----------------------------------------------------------------

    axes[4].plot(
        time,
        fields["energy_kinetic"],
        label="kinetic",
    )
    axes[4].plot(
        time,
        fields["energy_thermal"],
        label="thermal/potential",
    )
    axes[4].plot(
        time,
        fields["energy_total"],
        label="total",
        linewidth=2.0,
    )
    axes[4].set_ylabel("energy")
    axes[4].set_xlabel("time")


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
# Animation saving
# =====================================================================


def _resolve_static_time_index(time, time_index=None, requested_time=None):
    time = np.asarray(time, dtype=float)
    if time_index is not None and requested_time is not None:
        raise ValueError("Use only one of --time-index or --time.")
    if requested_time is not None:
        return int(np.argmin(np.abs(time - requested_time)))
    if time_index is None:
        return time.size - 1
    index = int(time_index)
    if index < 0:
        index += time.size
    if not 0 <= index < time.size:
        raise IndexError(f"time index {time_index} outside {time.size} saved records")
    return index


def static_panels(x, y, time, fields, names, time_index=None, requested_time=None):
    index = _resolve_static_time_index(time, time_index, requested_time)
    nplots=len(names); ncols=min(3,nplots); nrows=int(np.ceil(nplots/ncols))
    fig, axes=plt.subplots(nrows,ncols,figsize=(5.4*ncols,4.6*nrows),squeeze=False,constrained_layout=True)
    axes=axes.ravel(); extent=_scalar_extent(x,y)
    for ax,name in zip(axes,names):
        data=np.asarray(fields[name][index],dtype=float)
        if not np.all(np.isfinite(data)): raise ValueError(f"Non-finite {name} at index {index}")
        norm,cmap=_field_norm(name,data)
        im=ax.imshow(data,origin="lower",extent=extent,aspect="equal",cmap=cmap,norm=norm)
        ax.set_title(f"{name}, t={float(time[index]):.3f}"); ax.set_xlabel("x"); ax.set_ylabel("y")
        fig.colorbar(im,ax=ax,shrink=0.85)
    for ax in axes[nplots:]: ax.set_visible(False)
    return fig


def save_animation(
    animation_object,
    output_filename,
    interval,
    dpi=150,
):
    """
    Save an animation as GIF or MP4.

    GIF requires Pillow.

    MP4 requires FFmpeg.
    """

    output_path = Path(
        output_filename
    )

    suffix = (
        output_path.suffix.lower()
    )

    frames_per_second = max(
        1,
        round(
            1000
            / interval
        ),
    )

    if suffix == ".gif":

        writer = (
            animation.PillowWriter(
                fps=frames_per_second
            )
        )

    elif suffix == ".mp4":

        if not animation.writers.is_available(
            "ffmpeg"
        ):

            raise RuntimeError(
                "FFmpeg is unavailable. "
                "Install FFmpeg or save the animation as GIF."
            )

        writer = (
            animation.FFMpegWriter(
                fps=frames_per_second,
                bitrate=2400,
            )
        )

    else:

        raise ValueError(
            "Animations must be saved as .gif or .mp4."
        )

    animation_object.save(
        output_path,
        writer=writer,
        dpi=dpi,
    )


# =====================================================================
# Command-line interface
# =====================================================================


def parse_args(
    argv=None,
):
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
            "pvtendency",
            "timeseries",
            "surface",
            "jacobian",
            "quiver",
            "energy",
        ),
        default="scalar",
        help="Visualisation mode.",
    )

    parser.add_argument(
        "--field",
        choices=SCALAR_FIELDS,
        default="xi",
        help=(
            "Field used by scalar, surface, "
            "or quiver mode where applicable."
        ),
    )

    parser.add_argument(
        "--time-index", type=int, default=None,
        help="Saved-record index for static spatial plots; -1 selects the final state.",
    )
    parser.add_argument(
        "--time", type=float, default=None,
        help="Physical time for static spatial plots; nearest saved record is used.",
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
        "--arrow-stride",
        type=int,
        default=4,
        help=(
            "Spatial subsampling stride for quiver arrows."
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
            "Animations may be saved as GIF or MP4. "
            "Static time-series figures may be saved "
            "using a standard Matplotlib image extension."
        ),
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help=(
            "Output resolution for saved figures or animations."
        ),
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help=(
            "Do not open an interactive plotting window."
        ),
    )

    return (
        parser.parse_args(
            argv
        )
    )


# =====================================================================
# Main visualisation driver
# =====================================================================


def main(
    argv=None,
):
    """
    Run the requested visualisation mode.
    """

    args = (
        parse_args(
            argv
        )
    )

    input_path = Path(
        args.input
    )

    if not input_path.is_file():

        raise FileNotFoundError(
            input_path
        )


    # -----------------------------------------------------------------
    # Complete diagnostic time-series mode.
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
    # Dedicated energy mode.
    # -----------------------------------------------------------------

    elif args.mode == "energy":

        (
            x,
            y,
            time,
            fields,
        ) = (
            load_fields(
                input_path,
                ENERGY_FIELDS,
            )
        )

        figure = (
            energy_figure(
                time,
                fields,
            )
        )

        animation_object = None


    # -----------------------------------------------------------------
    # Standalone 3-D surface mode.
    # -----------------------------------------------------------------

    elif args.mode == "surface":

        validate_surface_field(
            args.field
        )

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
            surface_animation(
                x,
                y,
                time,
                fields[
                    args.field
                ],
                args.field,
                stride=args.stride,
                interval=args.interval,
            )
        )


    # -----------------------------------------------------------------
    # Circulation / quiver mode.
    # -----------------------------------------------------------------

    elif args.mode == "quiver":

        validate_quiver_field(
            args.field
        )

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
                    "u",
                    "v",
                ),
            )
        )

        (
            figure,
            animation_object,
        ) = (
            quiver_animation(
                x,
                y,
                time,
                fields[
                    args.field
                ],
                fields[
                    "u"
                ],
                fields[
                    "v"
                ],
                args.field,
                stride=args.stride,
                arrow_stride=args.arrow_stride,
                interval=args.interval,
            )
        )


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

        speed = (
            np.hypot(
                u_center,
                v_center,
            )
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
    # Dedicated signed Jacobian map.
    # -----------------------------------------------------------------

    elif args.mode == "pvtendency":
        _, _, time, fields = load_fields(input_path, PV_TENDENCY_TIME_SERIES_FIELDS)
        figure = plot_pv_tendency_time_series(time, fields)
        animation_object = None

    elif args.mode == "jacobian":

        (
            x,
            y,
            time,
            fields,
        ) = (
            load_fields(
                input_path,
                (
                    "signed_jacobian",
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
                    "signed_jacobian",
                ),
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

        if animation_object is None:

            figure.savefig(
                args.save,
                dpi=args.dpi,
            )

        else:

            save_animation(
                animation_object,
                args.save,
                args.interval,
                dpi=args.dpi,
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


