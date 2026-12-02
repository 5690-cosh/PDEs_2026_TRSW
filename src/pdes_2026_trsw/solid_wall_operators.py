"""
Bounded Arakawa C-grid spatial operators for the solid-wall TRSW model.

This module contains the spatial operators required by the frozen
solid-wall numerical design.

Important conventions
---------------------
Scalar fields:
    shape = (nx, ny)

u velocity:
    shape = (nx + 1, ny)

v velocity:
    shape = (nx, ny + 1)

Native relative vorticity:
    shape = (nx + 1, ny + 1)

The outer u faces coincide with the west/east physical walls.

The outer v faces coincide with the south/north physical walls.

No operator in this module uses periodic wrapping or opposite-wall data.

The thermal boundary condition is represented by one connected scalar
geometric trace. Cell-centred thermal values are never overwritten to
enforce that trace.

Zeros stored at constrained wall-normal momentum locations are numerical
placeholders only. They must not be interpreted as physical zero-normal-
gradient conditions.
"""

import numpy as np


# =====================================================================
# Basic utilities
# =====================================================================


def _as_float_array(array):
    """Return an array as floating-point NumPy data."""

    return np.asarray(
        array,
        dtype=float,
    )


def _validate_positive_spacing(
    spacing,
    name,
):
    """Validate a positive finite grid spacing."""

    spacing = float(
        spacing
    )

    if not np.isfinite(
        spacing
    ):
        raise ValueError(
            f"{name} must be finite."
        )

    if spacing <= 0.0:
        raise ValueError(
            f"{name} must be positive."
        )

    return spacing


def _validate_scalar_field(
    field,
    name="scalar field",
):
    """Validate a two-dimensional scalar-centred field."""

    field = _as_float_array(
        field
    )

    if field.ndim != 2:
        raise ValueError(
            f"{name} must be two-dimensional."
        )

    if (
        field.shape[0] < 3
        or field.shape[1] < 3
    ):
        raise ValueError(
            f"{name} must contain at least 3 x 3 cells."
        )

    return field


def _validate_connected_trace(
    trace,
):
    """
    Validate the single connected geometric thermal trace.

    The frozen model design permits one scalar trace only. Separate
    west/east/south/north traces are intentionally not supported.
    """

    trace_array = np.asarray(
        trace,
        dtype=float,
    )

    if trace_array.ndim != 0:
        raise ValueError(
            "The connected thermal trace must be one scalar value."
        )

    trace_value = float(
        trace_array
    )

    if not np.isfinite(
        trace_value
    ):
        raise ValueError(
            "The connected thermal trace must be finite."
        )

    return trace_value


# =====================================================================
# Generic bounded scalar derivatives
# =====================================================================


def _bounded_derivative(
    field,
    spacing,
    axis,
):
    """
    Differentiate a uniformly spaced field without periodic wrapping.

    Interior points use second-order centred differences.

    The first and last points use second-order one-sided differences.

    This operator is appropriate for generic scalar fields for which no
    geometric boundary trace has been prescribed.
    """

    field = _as_float_array(
        field
    )

    spacing = _validate_positive_spacing(
        spacing,
        "spacing",
    )

    if field.shape[axis] < 3:
        raise ValueError(
            "At least three points are required along the "
            "differentiated axis."
        )

    derivative = np.empty_like(
        field
    )

    slices = [
        slice(None)
    ] * field.ndim

    centre = slices.copy()
    plus = slices.copy()
    minus = slices.copy()

    centre[axis] = slice(
        1,
        -1,
    )

    plus[axis] = slice(
        2,
        None,
    )

    minus[axis] = slice(
        None,
        -2,
    )

    derivative[
        tuple(
            centre
        )
    ] = (
        field[
            tuple(
                plus
            )
        ]
        - field[
            tuple(
                minus
            )
        ]
    ) / (
        2.0
        * spacing
    )


    # -----------------------------------------------------------------
    # Lower boundary.
    # -----------------------------------------------------------------

    lower_0 = slices.copy()
    lower_1 = slices.copy()
    lower_2 = slices.copy()

    lower_0[axis] = 0
    lower_1[axis] = 1
    lower_2[axis] = 2

    derivative[
        tuple(
            lower_0
        )
    ] = (
        -3.0
        * field[
            tuple(
                lower_0
            )
        ]
        + 4.0
        * field[
            tuple(
                lower_1
            )
        ]
        - field[
            tuple(
                lower_2
            )
        ]
    ) / (
        2.0
        * spacing
    )


    # -----------------------------------------------------------------
    # Upper boundary.
    # -----------------------------------------------------------------

    upper_0 = slices.copy()
    upper_1 = slices.copy()
    upper_2 = slices.copy()

    upper_0[axis] = -1
    upper_1[axis] = -2
    upper_2[axis] = -3

    derivative[
        tuple(
            upper_0
        )
    ] = (
        3.0
        * field[
            tuple(
                upper_0
            )
        ]
        - 4.0
        * field[
            tuple(
                upper_1
            )
        ]
        + field[
            tuple(
                upper_2
            )
        ]
    ) / (
        2.0
        * spacing
    )

    return derivative


def scalar_gradient(
    field,
    dx,
    dy,
):
    """
    Return the bounded gradient of a generic scalar-centred field.

    No physical scalar boundary value is assumed.

    Returns
    -------
    dfield_dx, dfield_dy
        Arrays with the same shape as `field`.
    """

    field = _validate_scalar_field(
        field
    )

    dx = _validate_positive_spacing(
        dx,
        "dx",
    )

    dy = _validate_positive_spacing(
        dy,
        "dy",
    )

    dfield_dx = _bounded_derivative(
        field,
        dx,
        axis=0,
    )

    dfield_dy = _bounded_derivative(
        field,
        dy,
        axis=1,
    )

    return (
        dfield_dx,
        dfield_dy,
    )


# =====================================================================
# Fixed-trace thermal derivatives
# =====================================================================


def scalar_gradient_with_trace(
    field,
    dx,
    dy,
    trace,
):
    """
    Return the gradient of a scalar with one fixed geometric wall trace.

    The scalar values are stored at cell centres half a grid cell inside
    the physical walls.

    Interior derivatives use second-order centred differences.

    At the first and last scalar centres, the derivative uses the
    geometric boundary trace.

    For example, at the first west-adjacent scalar centre,

        df/dx =
            (-4/3 * C + f[0] + 1/3 * f[1]) / dx

    where C is the geometric wall value.

    This closure permits a nonzero normal derivative.

    It therefore does NOT impose a Neumann condition.
    """

    field = _validate_scalar_field(
        field
    )

    dx = _validate_positive_spacing(
        dx,
        "dx",
    )

    dy = _validate_positive_spacing(
        dy,
        "dy",
    )

    trace = _validate_connected_trace(
        trace
    )

    dfield_dx, dfield_dy = (
        scalar_gradient(
            field,
            dx,
            dy,
        )
    )


    # -----------------------------------------------------------------
    # West wall.
    # -----------------------------------------------------------------

    dfield_dx[
        0,
        :,
    ] = (
        -4.0
        * trace
        / 3.0
        + field[
            0,
            :,
        ]
        + field[
            1,
            :,
        ]
        / 3.0
    ) / dx


    # -----------------------------------------------------------------
    # East wall.
    # -----------------------------------------------------------------

    dfield_dx[
        -1,
        :,
    ] = (
        4.0
        * trace
        / 3.0
        - field[
            -1,
            :,
        ]
        - field[
            -2,
            :,
        ]
        / 3.0
    ) / dx


    # -----------------------------------------------------------------
    # South wall.
    # -----------------------------------------------------------------

    dfield_dy[
        :,
        0,
    ] = (
        -4.0
        * trace
        / 3.0
        + field[
            :,
            0,
        ]
        + field[
            :,
            1,
        ]
        / 3.0
    ) / dy


    # -----------------------------------------------------------------
    # North wall.
    # -----------------------------------------------------------------

    dfield_dy[
        :,
        -1,
    ] = (
        4.0
        * trace
        / 3.0
        - field[
            :,
            -1,
        ]
        - field[
            :,
            -2,
        ]
        / 3.0
    ) / dy

    return (
        dfield_dx,
        dfield_dy,
    )


# =====================================================================
# Scalar-to-face interpolation
# =====================================================================


def scalar_to_u(
    field,
    trace=None,
):
    """
    Interpolate a scalar-centred field to u faces.

    Interior faces use arithmetic averages.

    If `trace` is supplied, the west/east geometric wall-face values are
    set to that trace.

    If `trace` is omitted, the outer entries are filled from the nearest
    scalar centre. For dynamically constrained wall-normal momentum
    equations these outer entries are normally unused.
    """

    field = _validate_scalar_field(
        field
    )

    nx, ny = field.shape

    result = np.empty(
        (
            nx + 1,
            ny,
        ),
        dtype=float,
    )

    result[
        1:nx,
        :,
    ] = (
        0.5
        * (
            field[
                :-1,
                :,
            ]
            + field[
                1:,
                :,
            ]
        )
    )

    if trace is None:

        result[
            0,
            :,
        ] = field[
            0,
            :,
        ]

        result[
            -1,
            :,
        ] = field[
            -1,
            :,
        ]

    else:

        trace = _validate_connected_trace(
            trace
        )

        result[
            0,
            :,
        ] = trace

        result[
            -1,
            :,
        ] = trace

    return result


def scalar_to_v(
    field,
    trace=None,
):
    """
    Interpolate a scalar-centred field to v faces.

    Interior faces use arithmetic averages.

    If `trace` is supplied, the south/north geometric wall-face values
    are set to that trace.
    """

    field = _validate_scalar_field(
        field
    )

    nx, ny = field.shape

    result = np.empty(
        (
            nx,
            ny + 1,
        ),
        dtype=float,
    )

    result[
        :,
        1:ny,
    ] = (
        0.5
        * (
            field[
                :,
                :-1,
            ]
            + field[
                :,
                1:,
            ]
        )
    )

    if trace is None:

        result[
            :,
            0,
        ] = field[
            :,
            0,
        ]

        result[
            :,
            -1,
        ] = field[
            :,
            -1,
        ]

    else:

        trace = _validate_connected_trace(
            trace
        )

        result[
            :,
            0,
        ] = trace

        result[
            :,
            -1,
        ] = trace

    return result


# =====================================================================
# Face-to-centre interpolation
# =====================================================================


def u_to_center(
    u,
):
    """Interpolate bounded u-face velocity to scalar centres."""

    u = _as_float_array(
        u
    )

    if u.ndim != 2:
        raise ValueError(
            "u must be two-dimensional."
        )

    return (
        0.5
        * (
            u[
                :-1,
                :,
            ]
            + u[
                1:,
                :,
            ]
        )
    )


def v_to_center(
    v,
):
    """Interpolate bounded v-face velocity to scalar centres."""

    v = _as_float_array(
        v
    )

    if v.ndim != 2:
        raise ValueError(
            "v must be two-dimensional."
        )

    return (
        0.5
        * (
            v[
                :,
                :-1,
            ]
            + v[
                :,
                1:,
            ]
        )
    )


# =====================================================================
# Cross-velocity interpolation
# =====================================================================


def v_to_u(
    v,
):
    """
    Interpolate v to dynamically active u faces.

    Active u faces use the ordinary four-point bilinear C-grid average.

    The west/east wall-normal u faces are constrained degrees of freedom,
    so their cross-velocity entries are unused numerical placeholders
    and are set to zero.
    """

    v = _as_float_array(
        v
    )

    if v.ndim != 2:
        raise ValueError(
            "v must be two-dimensional."
        )

    nx = v.shape[0]
    ny = v.shape[1] - 1

    if ny < 1:
        raise ValueError(
            "Invalid v-grid shape."
        )

    result = np.zeros(
        (
            nx + 1,
            ny,
        ),
        dtype=float,
    )

    result[
        1:nx,
        :,
    ] = (
        0.25
        * (
            v[
                :-1,
                :-1,
            ]
            + v[
                :-1,
                1:,
            ]
            + v[
                1:,
                :-1,
            ]
            + v[
                1:,
                1:,
            ]
        )
    )

    return result


def u_to_v(
    u,
):
    """
    Interpolate u to dynamically active v faces.

    Active v faces use the ordinary four-point bilinear C-grid average.

    The south/north wall-normal v faces are constrained degrees of
    freedom, so their cross-velocity entries are unused numerical
    placeholders and are set to zero.
    """

    u = _as_float_array(
        u
    )

    if u.ndim != 2:
        raise ValueError(
            "u must be two-dimensional."
        )

    nx = u.shape[0] - 1
    ny = u.shape[1]

    if nx < 1:
        raise ValueError(
            "Invalid u-grid shape."
        )

    result = np.zeros(
        (
            nx,
            ny + 1,
        ),
        dtype=float,
    )

    result[
        :,
        1:ny,
    ] = (
        0.25
        * (
            u[
                :-1,
                :-1,
            ]
            + u[
                1:,
                :-1,
            ]
            + u[
                :-1,
                1:,
            ]
            + u[
                1:,
                1:,
            ]
        )
    )

    return result


# =====================================================================
# Velocity derivatives at native momentum locations
# =====================================================================


def ddx_u(
    u,
    dx,
):
    """
    Return du/dx at u faces.

    Active u faces use centred face-to-face differences.

    The exact wall values u=0 may therefore enter the stencil adjacent
    to west/east walls.

    The constrained wall-normal entries themselves are unused and are
    stored as zero.
    """

    u = _as_float_array(
        u
    )

    dx = _validate_positive_spacing(
        dx,
        "dx",
    )

    if u.ndim != 2:
        raise ValueError(
            "u must be two-dimensional."
        )

    if u.shape[0] < 3:
        raise ValueError(
            "u requires at least three x faces."
        )

    result = np.zeros_like(
        u
    )

    result[
        1:-1,
        :,
    ] = (
        u[
            2:,
            :,
        ]
        - u[
            :-2,
            :,
        ]
    ) / (
        2.0
        * dx
    )

    return result


def ddy_u(
    u,
    dy,
):
    """
    Return du/dy at u faces.

    Interior rows use centred differences.

    The first and last y rows use second-order one-sided differences.

    No tangential no-slip condition is imposed.
    """

    u = _as_float_array(
        u
    )

    dy = _validate_positive_spacing(
        dy,
        "dy",
    )

    if u.ndim != 2:
        raise ValueError(
            "u must be two-dimensional."
        )

    return _bounded_derivative(
        u,
        dy,
        axis=1,
    )


def ddx_v(
    v,
    dx,
):
    """
    Return dv/dx at v faces.

    Interior columns use centred differences.

    The first and last x columns use second-order one-sided differences.

    No tangential no-slip condition is imposed.
    """

    v = _as_float_array(
        v
    )

    dx = _validate_positive_spacing(
        dx,
        "dx",
    )

    if v.ndim != 2:
        raise ValueError(
            "v must be two-dimensional."
        )

    return _bounded_derivative(
        v,
        dx,
        axis=0,
    )


def ddy_v(
    v,
    dy,
):
    """
    Return dv/dy at v faces.

    Active v faces use centred face-to-face differences.

    The exact wall values v=0 may enter the stencil adjacent to the
    south/north walls.

    The constrained wall-normal entries themselves are unused and are
    stored as zero.
    """

    v = _as_float_array(
        v
    )

    dy = _validate_positive_spacing(
        dy,
        "dy",
    )

    if v.ndim != 2:
        raise ValueError(
            "v must be two-dimensional."
        )

    if v.shape[1] < 3:
        raise ValueError(
            "v requires at least three y faces."
        )

    result = np.zeros_like(
        v
    )

    result[
        :,
        1:-1,
    ] = (
        v[
            :,
            2:,
        ]
        - v[
            :,
            :-2,
        ]
    ) / (
        2.0
        * dy
    )

    return result


# =====================================================================
# Scalar normal gradients at active momentum faces
# =====================================================================


def scalar_normal_gradient_to_u(
    field,
    dx,
):
    """
    Return the x-gradient of a scalar at u faces.

    Interior u faces use adjacent scalar-centre differences.

    The west/east wall entries are zero numerical placeholders because
    those wall-normal momentum degrees of freedom are constrained.

    These zeros do NOT mean that the physical wall-normal scalar
    gradient is zero.
    """

    field = _validate_scalar_field(
        field
    )

    dx = _validate_positive_spacing(
        dx,
        "dx",
    )

    nx, ny = field.shape

    result = np.zeros(
        (
            nx + 1,
            ny,
        ),
        dtype=float,
    )

    result[
        1:nx,
        :,
    ] = (
        field[
            1:,
            :,
        ]
        - field[
            :-1,
            :,
        ]
    ) / dx

    return result


def scalar_normal_gradient_to_v(
    field,
    dy,
):
    """
    Return the y-gradient of a scalar at v faces.

    Interior v faces use adjacent scalar-centre differences.

    The south/north wall entries are zero numerical placeholders because
    those wall-normal momentum degrees of freedom are constrained.

    These zeros do NOT mean that the physical wall-normal scalar
    gradient is zero.
    """

    field = _validate_scalar_field(
        field
    )

    dy = _validate_positive_spacing(
        dy,
        "dy",
    )

    nx, ny = field.shape

    result = np.zeros(
        (
            nx,
            ny + 1,
        ),
        dtype=float,
    )

    result[
        :,
        1:ny,
    ] = (
        field[
            :,
            1:,
        ]
        - field[
            :,
            :-1,
        ]
    ) / dy

    return result


# =====================================================================
# Exact impermeability
# =====================================================================


def enforce_impermeability(
    u,
    v,
    copy=True,
):
    """
    Enforce exact wall-normal velocity constraints.

    West/east:
        u = 0

    South/north:
        v = 0

    Tangential velocity is not modified.
    """

    if copy:

        u_out = _as_float_array(
            u
        ).copy()

        v_out = _as_float_array(
            v
        ).copy()

    else:

        u_out = u
        v_out = v

    if (
        np.ndim(
            u_out
        )
        != 2
    ):
        raise ValueError(
            "u must be two-dimensional."
        )

    if (
        np.ndim(
            v_out
        )
        != 2
    ):
        raise ValueError(
            "v must be two-dimensional."
        )

    u_out[
        0,
        :,
    ] = 0.0

    u_out[
        -1,
        :,
    ] = 0.0

    v_out[
        :,
        0,
    ] = 0.0

    v_out[
        :,
        -1,
    ] = 0.0

    return (
        u_out,
        v_out,
    )


# =====================================================================
# Conservative flux divergence
# =====================================================================


def flux_divergence(
    flux_x,
    flux_y,
    dx,
    dy,
):
    """
    Return the conservative divergence of shared C-grid face fluxes.

    Parameters
    ----------
    flux_x
        Shape (nx + 1, ny).

    flux_y
        Shape (nx, ny + 1).

    Returns
    -------
    divergence
        Shape (nx, ny).

    If the physical wall fluxes are exactly zero, the domain sum of this
    divergence telescopes to roundoff.
    """

    flux_x = _as_float_array(
        flux_x
    )

    flux_y = _as_float_array(
        flux_y
    )

    dx = _validate_positive_spacing(
        dx,
        "dx",
    )

    dy = _validate_positive_spacing(
        dy,
        "dy",
    )

    if (
        flux_x.ndim != 2
        or flux_y.ndim != 2
    ):
        raise ValueError(
            "Flux arrays must be two-dimensional."
        )

    if (
        flux_x.shape[0]
        != flux_y.shape[0] + 1
    ):
        raise ValueError(
            "flux_x and flux_y have incompatible x dimensions."
        )

    if (
        flux_y.shape[1]
        != flux_x.shape[1] + 1
    ):
        raise ValueError(
            "flux_x and flux_y have incompatible y dimensions."
        )

    divergence = (
        (
            flux_x[
                1:,
                :,
            ]
            - flux_x[
                :-1,
                :,
            ]
        )
        / dx
        + (
            flux_y[
                :,
                1:,
            ]
            - flux_y[
                :,
                :-1,
            ]
        )
        / dy
    )

    return divergence


# =====================================================================
# Boundary half-cell derivative helper
# =====================================================================


def _half_cell_boundary_derivatives(
    field,
    spacing,
    axis,
):
    """
    Return second-order derivatives at the two geometric boundaries.

    The input values lie half a grid spacing inside the boundary.

    For points at

        h/2, 3h/2, 5h/2,

    the derivative at the geometric boundary is

        (-2 f0 + 3 f1 - f2) / h.

    The reflected formula is used at the opposite boundary.
    """

    field = _as_float_array(
        field
    )

    spacing = _validate_positive_spacing(
        spacing,
        "spacing",
    )

    if field.shape[axis] < 3:
        raise ValueError(
            "At least three same-side interior values are required."
        )

    slices = [
        slice(None)
    ] * field.ndim


    # -----------------------------------------------------------------
    # Lower boundary.
    # -----------------------------------------------------------------

    lower_0 = slices.copy()
    lower_1 = slices.copy()
    lower_2 = slices.copy()

    lower_0[axis] = 0
    lower_1[axis] = 1
    lower_2[axis] = 2

    lower = (
        -2.0
        * field[
            tuple(
                lower_0
            )
        ]
        + 3.0
        * field[
            tuple(
                lower_1
            )
        ]
        - field[
            tuple(
                lower_2
            )
        ]
    ) / spacing


    # -----------------------------------------------------------------
    # Upper boundary.
    # -----------------------------------------------------------------

    upper_0 = slices.copy()
    upper_1 = slices.copy()
    upper_2 = slices.copy()

    upper_0[axis] = -1
    upper_1[axis] = -2
    upper_2[axis] = -3

    upper = (
        2.0
        * field[
            tuple(
                upper_0
            )
        ]
        - 3.0
        * field[
            tuple(
                upper_1
            )
        ]
        + field[
            tuple(
                upper_2
            )
        ]
    ) / spacing

    return (
        lower,
        upper,
    )


# =====================================================================
# Native corner vorticity
# =====================================================================


def relative_vorticity_corner(
    u,
    v,
    dx,
    dy,
):
    """
    Compute native C-grid relative vorticity at geometric corners.

    The definition is

        zeta = dv/dx - du/dy.

    Interior corners use the natural staggered centred curl.

    Physical boundary corners use second-order one-sided half-cell
    formulas based exclusively on same-side interior data.

    No periodic wrapping or opposite-wall data is used.
    """

    u = _as_float_array(
        u
    )

    v = _as_float_array(
        v
    )

    dx = _validate_positive_spacing(
        dx,
        "dx",
    )

    dy = _validate_positive_spacing(
        dy,
        "dy",
    )

    if (
        u.ndim != 2
        or v.ndim != 2
    ):
        raise ValueError(
            "u and v must be two-dimensional."
        )

    nx = (
        u.shape[0]
        - 1
    )

    ny = (
        v.shape[1]
        - 1
    )

    if u.shape != (
        nx + 1,
        ny,
    ):
        raise ValueError(
            "Invalid u-grid shape."
        )

    if v.shape != (
        nx,
        ny + 1,
    ):
        raise ValueError(
            "Invalid v-grid shape."
        )

    if (
        nx < 3
        or ny < 3
    ):
        raise ValueError(
            "At least 3 x 3 scalar cells are required."
        )


    # -----------------------------------------------------------------
    # dv/dx at geometric corners.
    # -----------------------------------------------------------------

    dv_dx = np.empty(
        (
            nx + 1,
            ny + 1,
        ),
        dtype=float,
    )

    dv_dx[
        1:nx,
        :,
    ] = (
        v[
            1:,
            :,
        ]
        - v[
            :-1,
            :,
        ]
    ) / dx

    (
        dv_dx[
            0,
            :,
        ],
        dv_dx[
            -1,
            :,
        ],
    ) = (
        _half_cell_boundary_derivatives(
            v,
            dx,
            axis=0,
        )
    )


    # -----------------------------------------------------------------
    # du/dy at geometric corners.
    # -----------------------------------------------------------------

    du_dy = np.empty(
        (
            nx + 1,
            ny + 1,
        ),
        dtype=float,
    )

    du_dy[
        :,
        1:ny,
    ] = (
        u[
            :,
            1:,
        ]
        - u[
            :,
            :-1,
        ]
    ) / dy

    (
        du_dy[
            :,
            0,
        ],
        du_dy[
            :,
            -1,
        ],
    ) = (
        _half_cell_boundary_derivatives(
            u,
            dy,
            axis=1,
        )
    )

    return (
        dv_dx
        - du_dy
    )


def corner_to_center(
    corner_field,
):
    """
    Average a geometric-corner field to scalar centres.

    Each scalar-centred value is the arithmetic average of its four
    surrounding corner values.
    """

    corner_field = _as_float_array(
        corner_field
    )

    if corner_field.ndim != 2:
        raise ValueError(
            "corner_field must be two-dimensional."
        )

    if (
        corner_field.shape[0] < 2
        or corner_field.shape[1] < 2
    ):
        raise ValueError(
            "corner_field is too small."
        )

    return (
        0.25
        * (
            corner_field[
                :-1,
                :-1,
            ]
            + corner_field[
                1:,
                :-1,
            ]
            + corner_field[
                :-1,
                1:,
            ]
            + corner_field[
                1:,
                1:,
            ]
        )
    )


# Compatibility alias.
corner_to_scalar = (
    corner_to_center
)


def relative_vorticity(
    u,
    v,
    dx,
    dy,
):
    """
    Return scalar-centred relative vorticity.

    Native curl is first evaluated at geometric corners and then averaged
    to scalar centres.
    """

    corner_vorticity = (
        relative_vorticity_corner(
            u,
            v,
            dx,
            dy,
        )
    )

    return corner_to_center(
        corner_vorticity
    )


# =====================================================================
# Thickness-buoyancy interaction
# =====================================================================


def signed_jacobian(
    D,
    theta,
    dx,
    dy,
    theta_trace,
):
    """
    Return

        J(D, theta)
            = D_x * theta_y
              - D_y * theta_x.

    D uses the generic bounded scalar derivative.

    theta uses the fixed connected geometric thermal trace.
    """

    D = _validate_scalar_field(
        D,
        name="D",
    )

    theta = _validate_scalar_field(
        theta,
        name="theta",
    )

    if D.shape != theta.shape:
        raise ValueError(
            "D and theta must have the same shape."
        )

    D_x, D_y = (
        scalar_gradient(
            D,
            dx,
            dy,
        )
    )

    theta_x, theta_y = (
        scalar_gradient_with_trace(
            theta,
            dx,
            dy,
            theta_trace,
        )
    )

    return (
        D_x
        * theta_y
        - D_y
        * theta_x
    )


def misalignment_angle(
    D,
    theta,
    dx,
    dy,
    theta_trace,
    relative_tolerance=1.0e-10,
    absolute_tolerance=1.0e-14,
):
    """
    Return the angle between grad(D) and grad(theta).

    The result lies in [0, pi].

    Where either gradient magnitude is below the scale-aware tolerance,
    the angle is returned as NaN.
    """

    D = _validate_scalar_field(
        D,
        name="D",
    )

    theta = _validate_scalar_field(
        theta,
        name="theta",
    )

    if D.shape != theta.shape:
        raise ValueError(
            "D and theta must have the same shape."
        )

    D_x, D_y = (
        scalar_gradient(
            D,
            dx,
            dy,
        )
    )

    theta_x, theta_y = (
        scalar_gradient_with_trace(
            theta,
            dx,
            dy,
            theta_trace,
        )
    )

    D_magnitude = np.hypot(
        D_x,
        D_y,
    )

    theta_magnitude = np.hypot(
        theta_x,
        theta_y,
    )

    D_tolerance = max(
        float(
            absolute_tolerance
        ),
        float(
            relative_tolerance
        )
        * float(
            np.nanmax(
                D_magnitude
            )
        ),
    )

    theta_tolerance = max(
        float(
            absolute_tolerance
        ),
        float(
            relative_tolerance
        )
        * float(
            np.nanmax(
                theta_magnitude
            )
        ),
    )

    valid = (
        np.isfinite(
            D_magnitude
        )
        & np.isfinite(
            theta_magnitude
        )
        & (
            D_magnitude
            > D_tolerance
        )
        & (
            theta_magnitude
            > theta_tolerance
        )
    )

    angle = np.full(
        D.shape,
        np.nan,
        dtype=float,
    )

    cosine = np.zeros(
        D.shape,
        dtype=float,
    )

    cosine[
        valid
    ] = (
        D_x[
            valid
        ]
        * theta_x[
            valid
        ]
        + D_y[
            valid
        ]
        * theta_y[
            valid
        ]
    ) / (
        D_magnitude[
            valid
        ]
        * theta_magnitude[
            valid
        ]
    )

    cosine[
        valid
    ] = np.clip(
        cosine[
            valid
        ],
        -1.0,
        1.0,
    )

    angle[
        valid
    ] = np.arccos(
        cosine[
            valid
        ]
    )

    return angle


# =====================================================================
# Vorticity and PV helpers
# =====================================================================


def total_vorticity(
    zeta,
    f0,
    epsilon,
):
    """
    Return the authoritative nondimensional total vorticity

        f0 + epsilon * zeta.
    """

    zeta = _as_float_array(
        zeta
    )

    return (
        float(
            f0
        )
        + float(
            epsilon
        )
        * zeta
    )


def potential_vorticity(
    total,
    D,
):
    """
    Return

        q = total_vorticity / D.
    """

    total = _as_float_array(
        total
    )

    D = _as_float_array(
        D
    )

    if total.shape != D.shape:
        raise ValueError(
            "total vorticity and D must have the same shape."
        )

    if not np.all(
        np.isfinite(
            D
        )
    ):
        raise ValueError(
            "D contains non-finite values."
        )

    if np.any(
        D <= 0.0
    ):
        raise ValueError(
            "D must be strictly positive."
        )

    return (
        total
        / D
    )


def pv_source(
    jacobian,
    D,
):
    """
    Return the theoretical TRSW PV source

        J(D, theta) / (2 D).
    """

    jacobian = _as_float_array(
        jacobian
    )

    D = _as_float_array(
        D
    )

    if jacobian.shape != D.shape:
        raise ValueError(
            "jacobian and D must have the same shape."
        )

    if np.any(
        D <= 0.0
    ):
        raise ValueError(
            "D must be strictly positive."
        )

    return (
        jacobian
        / (
            2.0
            * D
        )
    )


# =====================================================================
# Material scalar advection
# =====================================================================


def material_advection(
    scalar,
    u,
    v,
    dx,
    dy,
    trace=None,
):
    """
    Return

        u_c * scalar_x
        + v_c * scalar_y

    at scalar centres.

    If `trace` is supplied, the scalar gradient uses the fixed connected
    geometric trace.

    Otherwise the generic bounded scalar gradient is used.
    """

    scalar = _validate_scalar_field(
        scalar
    )

    if trace is None:

        scalar_x, scalar_y = (
            scalar_gradient(
                scalar,
                dx,
                dy,
            )
        )

    else:

        scalar_x, scalar_y = (
            scalar_gradient_with_trace(
                scalar,
                dx,
                dy,
                trace,
            )
        )

    u_center = (
        u_to_center(
            u
        )
    )

    v_center = (
        v_to_center(
            v
        )
    )

    if (
        u_center.shape
        != scalar.shape
    ):
        raise ValueError(
            "u is incompatible with the scalar grid."
        )

    if (
        v_center.shape
        != scalar.shape
    ):
        raise ValueError(
            "v is incompatible with the scalar grid."
        )

    return (
        u_center
        * scalar_x
        + v_center
        * scalar_y
    )


