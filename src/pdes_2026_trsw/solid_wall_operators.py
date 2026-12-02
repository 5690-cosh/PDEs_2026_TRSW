"""Boundary-aware second-order operators for a bounded Arakawa C-grid.

No function uses periodic wrapping. Array ordering is (x, y):

    scalar fields : (nx, ny)
    u             : (nx+1, ny)
    v             : (nx, ny+1)
    corner fields : (nx+1, ny+1)

The physical walls are represented explicitly by the outer u and v faces.
"""

from __future__ import annotations

import numpy as np


def _as_float(a):
    """Return an array as float64 without imposing periodic behavior."""

    return np.asarray(
        a,
        dtype=np.float64,
    )


def _derivative_uniform(
    a,
    h,
    axis,
):
    """Second-order derivative on a uniformly spaced bounded grid.

    Interior points use centered differences.

    The first and last points use second-order three-point
    one-sided differences.

    No opposite-wall values are used.
    """



    a = _as_float(a)

    h = float(h)

    if h <= 0.0:
        raise ValueError(
            "grid spacing must be positive"
        )

    if a.shape[axis] < 3:
        raise ValueError(
            "at least three points are required "
            "for a second-order bounded derivative"
        )

    out = np.empty_like(a)

    sl = [slice(None)] * a.ndim

    # -------------------------------------------------------------
    # Interior centered derivative.
    # -------------------------------------------------------------

    sc = sl.copy()
    sp = sl.copy()
    sm = sl.copy()

    sc[axis] = slice(1, -1)
    sp[axis] = slice(2, None)
    sm[axis] = slice(None, -2)

    out[tuple(sc)] = (
        a[tuple(sp)]
        - a[tuple(sm)]
    ) / (
        2.0 * h
    )


    # -------------------------------------------------------------
    # Lower boundary.
    #
    # f'(x0) =
    #
    #     (-3 f0 + 4 f1 - f2) / (2 h)
    #
    # -------------------------------------------------------------

    s0 = sl.copy()
    s1 = sl.copy()
    s2 = sl.copy()

    s0[axis] = 0
    s1[axis] = 1
    s2[axis] = 2

    out[tuple(s0)] = (
        -3.0 * a[tuple(s0)]
        + 4.0 * a[tuple(s1)]
        - a[tuple(s2)]
    ) / (
        2.0 * h
    )

    # -------------------------------------------------------------
    # Upper boundary.
    #
    # f'(xN) =
    #
    #     (3 fN - 4 fN-1 + fN-2) / (2 h)
    #
    # -------------------------------------------------------------

    se = sl.copy()
    se1 = sl.copy()
    se2 = sl.copy()

    se[axis] = -1
    se1[axis] = -2
    se2[axis] = -3

    out[tuple(se)] = (
        3.0 * a[tuple(se)]
        - 4.0 * a[tuple(se1)]
        + a[tuple(se2)]
    ) / (
        2.0 * h
    )

    return out

def scalar_gradient(
    a,
    dx,
    dy,
):
    """Gradient of a scalar-centred field on the bounded grid.

    Interior derivatives are second-order centered.

    The first and last scalar centres use second-order one-sided
    derivatives.

    This operator is appropriate for scalar fields for which no
    geometric wall value has been prescribed explicitly.
    """

    a = _as_float(a)

    if a.ndim != 2:
        raise ValueError(
            "scalar field must be two-dimensional"
        )

    ax = _derivative_uniform(
        a,
        dx,
        axis=0,
    )

    ay = _derivative_uniform(
        a,
        dy,
        axis=1,
    )

    return ax, ay


def _trace_vector(
    trace,
    n,
    name,
):
    """Convert a scalar or one-dimensional wall trace to an array."""

    t = np.asarray(
        trace,
        dtype=np.float64,
    )

    if t.ndim == 0:
        return np.full(
            n,
            float(t),
            dtype=np.float64,
        )

    if t.shape != (n,):
        raise ValueError(
            f"{name} trace must be scalar "
            f"or have shape {(n,)}"
        )

    return t


def _unpack_trace(
    trace,
    nx,
    ny,
):
    """Return west, east, south and north boundary traces."""

    if isinstance(
        trace,
        dict,
    ):

        west = _trace_vector(
            trace["west"],
            ny,
            "west",
        )

        east = _trace_vector(
            trace["east"],
            ny,
            "east",
        )

        south = _trace_vector(
            trace["south"],
            nx,
            "south",
        )

        north = _trace_vector(
            trace["north"],
            nx,
            "north",
        )

    elif (
        isinstance(
            trace,
            (tuple, list),
        )
        and len(trace) == 4
    ):

        west = _trace_vector(
            trace[0],
            ny,
            "west",
        )

        east = _trace_vector(
            trace[1],
            ny,
            "east",
        )

        south = _trace_vector(
            trace[2],
            nx,
            "south",
        )

        north = _trace_vector(
            trace[3],
            nx,
            "north",
        )

    else:

        # One connected constant boundary trace.
        west = _trace_vector(
            trace,
            ny,
            "west",
        )

        east = _trace_vector(
            trace,
            ny,
            "east",
        )

        south = _trace_vector(
            trace,
            nx,
            "south",
        )

        north = _trace_vector(
            trace,
            nx,
            "north",
        )

    return (
        west,
        east,
        south,
        north,
    )

def scalar_gradient_with_trace(
    a,
    dx,
    dy,
    trace,
):
    """Gradient using a prescribed scalar value on the geometric walls.

    This operator is used for the thermal variable when the fixed
    connected boundary trace is known.

    For example, at the first west-adjacent scalar centre,

        x = dx / 2,

    the normal derivative is

        da/dx =
            (
                -4 trace / 3
                + a[0]
                + a[1] / 3
            ) / dx.

    This is second-order accurate at x=dx/2 using the geometric wall
    value at x=0.

    Reflected formulas are used at the east, south and north walls.

    Tangential derivatives remain bounded-grid derivatives and do not
    use opposite-wall data.
    """

    a = _as_float(a)

    if a.ndim != 2:
        raise ValueError(
            "scalar field must be two-dimensional"
        )

    if min(a.shape) < 3:
        raise ValueError(
            "at least 3 x 3 scalar cells are required"
        )

    nx, ny = a.shape

    (
        west,
        east,
        south,
        north,
    ) = _unpack_trace(
        trace,
        nx,
        ny,
    )

    ax, ay = scalar_gradient(
        a,
        dx,
        dy,
    )

    # -------------------------------------------------------------
    # West-adjacent scalar centres.
    # -------------------------------------------------------------

    ax[0, :] = (
        -4.0 * west / 3.0
        + a[0, :]
        + a[1, :] / 3.0
    ) / dx

    # -------------------------------------------------------------
    # East-adjacent scalar centres.
    # -------------------------------------------------------------

    ax[-1, :] = (
        4.0 * east / 3.0
        - a[-1, :]
        - a[-2, :] / 3.0
    ) / dx

    # -------------------------------------------------------------
    # South-adjacent scalar centres.
    # -------------------------------------------------------------

    ay[:, 0] = (
        -4.0 * south / 3.0
        + a[:, 0]
        + a[:, 1] / 3.0
    ) / dy

    # -------------------------------------------------------------
    # North-adjacent scalar centres.
    # -------------------------------------------------------------

    ay[:, -1] = (
        4.0 * north / 3.0
        - a[:, -1]
        - a[:, -2] / 3.0
    ) / dy

    return ax, ay

def scalar_to_u(
    a,
    boundary_trace=None,
):
    """Interpolate a scalar-centred field to u faces.

    Interior u faces use arithmetic averaging.

    If boundary_trace is supplied, its west/east values are used
    directly on the physical wall faces.

    Otherwise the scalar is linearly extrapolated to the wall.
    """

    a = _as_float(a)

    nx, ny = a.shape

    out = np.empty(
        (
            nx + 1,
            ny,
        ),
        dtype=np.float64,
    )

    # Interior vertical faces.
    out[1:nx, :] = (
        0.5
        * (
            a[:-1, :]
            + a[1:, :]
        )
    )

    if boundary_trace is None:

        # Second-order point-value extrapolation to the walls.
        out[0, :] = (
            1.5 * a[0, :]
            - 0.5 * a[1, :]
        )

        out[-1, :] = (
            1.5 * a[-1, :]
            - 0.5 * a[-2, :]
        )

    else:

        (
            west,
            east,
            _,
            _,
        ) = _unpack_trace(
            boundary_trace,
            nx,
            ny,
        )

        out[0, :] = west
        out[-1, :] = east

    return out

def scalar_to_v(
    a,
    boundary_trace=None,
):
    """Interpolate a scalar-centred field to v faces.

    Interior v faces use arithmetic averaging.

    If boundary_trace is supplied, its south/north values are used
    directly on the physical wall faces.

    Otherwise the scalar is linearly extrapolated to the wall.
    """

    a = _as_float(a)

    nx, ny = a.shape

    out = np.empty(
        (
            nx,
            ny + 1,
        ),
        dtype=np.float64,
    )


    # Interior horizontal faces.
    out[:, 1:ny] = (
        0.5
        * (
            a[:, :-1]
            + a[:, 1:]
        )
    )

    if boundary_trace is None:

        out[:, 0] = (
            1.5 * a[:, 0]
            - 0.5 * a[:, 1]
        )

        out[:, -1] = (
            1.5 * a[:, -1]
            - 0.5 * a[:, -2]
        )


    else:

        (
            _,
            _,
            south,
            north,
        ) = _unpack_trace(
            boundary_trace,
            nx,
            ny,
        )

        out[:, 0] = south
        out[:, -1] = north

    return out

def scalar_normal_gradient_to_u(
    a,
    dx,
):
    """Normal scalar derivative at u faces.

    Interior vertical faces use the difference between the two
    neighbouring scalar centres.

    The physical west/east wall entries are set to zero because the
    corresponding normal velocity tendencies are constrained exactly
    by impermeability and are not evolved dynamically.
    """

    a = _as_float(a)

    nx, ny = a.shape

    out = np.zeros(
        (
            nx + 1,
            ny,
        ),
        dtype=np.float64,
    )

    out[1:nx, :] = (
        a[1:, :]
        - a[:-1, :]
    ) / dx

    return out
def scalar_normal_gradient_to_v(
    a,
    dy,
):
    """Normal scalar derivative at v faces.

    Interior horizontal faces use the difference between neighbouring
    scalar centres.

    Physical south/north wall entries are zero because the normal
    velocity tendencies are constrained by impermeability.
    """

    a = _as_float(a)

    nx, ny = a.shape

    out = np.zeros(
        (
            nx,
            ny + 1,
        ),
        dtype=np.float64,
    )

    out[:, 1:ny] = (
        a[:, 1:]
        - a[:, :-1]
    ) / dy

    return out
def u_to_center(
    u,
):
    """Average u from vertical faces to scalar centres."""

    u = _as_float(u)

    return (
        0.5
        * (
            u[:-1, :]
            + u[1:, :]
        )
    )


def v_to_center(
    v,
):
    """Average v from horizontal faces to scalar centres."""

    v = _as_float(v)

    return (
        0.5
        * (
            v[:, :-1]
            + v[:, 1:]
        )
    )

def v_to_u(
    v,
):
    """Interpolate v to u locations.

    Interior u faces use the four surrounding v values.

    At west/east walls, v is linearly extrapolated from the nearest
    two x-centred columns before averaging in y.

    This does not impose a no-slip tangential-velocity condition.
    """

    v = _as_float(v)

    nx, nyp1 = v.shape

    ny = nyp1 - 1

    if nx < 2:
        raise ValueError(
            "at least two x-centred v columns are required"
        )

    out = np.empty(
        (
            nx + 1,
            ny,
        ),
        dtype=np.float64,
    )

    # Interior u faces.
    out[1:nx, :] = (
        0.25
        * (
            v[:-1, :-1]
            + v[:-1, 1:]
            + v[1:, :-1]
            + v[1:, 1:]
        )
    )

    # Extrapolate v to the west/east geometric walls.
    west_v = (
        1.5 * v[0, :]
        - 0.5 * v[1, :]
    )

    east_v = (
        1.5 * v[-1, :]
        - 0.5 * v[-2, :]
    )

    out[0, :] = (
        0.5
        * (
            west_v[:-1]
            + west_v[1:]
        )
    )

    out[-1, :] = (
        0.5
        * (
            east_v[:-1]
            + east_v[1:]
        )
    )

    return out
def u_to_v(
    u,
):
    """Interpolate u to v locations.

    Interior v faces use the four surrounding u values.

    At south/north walls, u is linearly extrapolated from the nearest
    two y-centred rows before averaging in x.

    This does not impose a no-slip tangential-velocity condition.
    """

    u = _as_float(u)

    nxp1, ny = u.shape

    nx = nxp1 - 1

    if ny < 2:
        raise ValueError(
            "at least two y-centred u rows are required"
        )

    out = np.empty(
        (
            nx,
            ny + 1,
        ),
        dtype=np.float64,
    )

    # Interior v faces.
    out[:, 1:ny] = (
        0.25
        * (
            u[:-1, :-1]
            + u[1:, :-1]
            + u[:-1, 1:]
            + u[1:, 1:]
        )
    )

    # Extrapolate u to the south/north geometric walls.
    south_u = (
        1.5 * u[:, 0]
        - 0.5 * u[:, 1]
    )

    north_u = (
        1.5 * u[:, -1]
        - 0.5 * u[:, -2]
    )

    out[:, 0] = (
        0.5
        * (
            south_u[:-1]
            + south_u[1:]
        )
    )

    out[:, -1] = (
        0.5
        * (
            north_u[:-1]
            + north_u[1:]
        )
    )

    return out
def ddx_u(
    u,
    dx,
):
    """x derivative of u at u locations."""

    return _derivative_uniform(
        u,
        dx,
        axis=0,
    )


def ddy_u(
    u,
    dy,
):
    """y derivative of u at u locations."""

    return _derivative_uniform(
        u,
        dy,
        axis=1,
    )
def ddx_v(
    v,
    dx,
):
    """x derivative of v at v locations."""

    return _derivative_uniform(
        v,
        dx,
        axis=0,
    )


def ddy_v(
    v,
    dy,
):
    """y derivative of v at v locations."""

    return _derivative_uniform(
        v,
        dy,
        axis=1,
    )

def flux_divergence(
    flux_x,
    flux_y,
    dx,
    dy,
):
    """Conservative face-flux divergence at scalar centres.

    flux_x has shape

        (nx+1, ny)

    and flux_y has shape

        (nx, ny+1).

    With zero normal wall fluxes, the domain sum telescopes exactly
    to zero up to floating-point roundoff.
    """

    flux_x = _as_float(
        flux_x
    )

    flux_y = _as_float(
        flux_y
    )

    if (
        flux_x.shape[0]
        != flux_y.shape[0] + 1
    ):
        raise ValueError(
            "incompatible x dimensions "
            "for C-grid fluxes"
        )

    if (
        flux_y.shape[1]
        != flux_x.shape[1] + 1
    ):
        raise ValueError(
            "incompatible y dimensions "
            "for C-grid fluxes"
        )

    return (
        (
            flux_x[1:, :]
            - flux_x[:-1, :]
        )
        / dx
        + (
            flux_y[:, 1:]
            - flux_y[:, :-1]
        )
        / dy
    )
def enforce_impermeability(
    u,
    v,
    copy=True,
):
    """Enforce the solid-wall normal-velocity condition.

    West/east walls:

        u = 0

    South/north walls:

        v = 0

    Tangential velocity components are not modified.
    """

    if copy:

        uu = _as_float(
            u
        ).copy()

        vv = _as_float(
            v
        ).copy()

    else:

        uu = u
        vv = v

    uu[0, :] = 0.0
    uu[-1, :] = 0.0

    vv[:, 0] = 0.0
    vv[:, -1] = 0.0

    return uu, vv
def _half_offset_wall_derivative(
    a,
    h,
    axis,
):
    """Derivative on geometric walls from half-cell-offset samples.

    For samples at

        h/2, 3h/2, 5h/2,

    the lower-wall derivative is

        (-2 f0 + 3 f1 - f2) / h.

    The reflected formula is used at the upper wall.
    """

    a = _as_float(a)

    if a.shape[axis] < 3:
        raise ValueError(
            "three half-offset samples "
            "are required"
        )

    sl = [slice(None)] * a.ndim

    s0 = sl.copy()
    s1 = sl.copy()
    s2 = sl.copy()

    s0[axis] = 0
    s1[axis] = 1
    s2[axis] = 2

    se = sl.copy()
    se1 = sl.copy()
    se2 = sl.copy()

    se[axis] = -1
    se1[axis] = -2
    se2[axis] = -3

    lower = (
        -2.0 * a[tuple(s0)]
        + 3.0 * a[tuple(s1)]
        - a[tuple(s2)]
    ) / h

    upper = (
        2.0 * a[tuple(se)]
        - 3.0 * a[tuple(se1)]
        + a[tuple(se2)]
    ) / h

    return lower, upper


def relative_vorticity_corner(
    u,
    v,
    dx,
    dy,
):
    """C-grid relative vorticity at all geometric corners.

    The relative vorticity is

        zeta = v_x - u_y.

    Interior corner derivatives use adjacent staggered velocity
    values.

    Wall-corner derivatives use second-order half-offset boundary
    formulas.
    """

    u = _as_float(
        u
    )

    v = _as_float(
        v
    )

    nx = (
        u.shape[0]
        - 1
    )

    ny = (
        v.shape[1]
        - 1
    )

    if (
        u.shape
        != (
            nx + 1,
            ny,
        )
    ):
        raise ValueError(
            "invalid bounded C-grid u shape"
        )

    if (
        v.shape
        != (
            nx,
            ny + 1,
        )
    ):
        raise ValueError(
            "invalid bounded C-grid v shape"
        )

    dvdx = np.empty(
        (
            nx + 1,
            ny + 1,
        ),
        dtype=np.float64,
    )

    dudy = np.empty_like(
        dvdx
    )

    # -------------------------------------------------------------
    # v_x at corners.
    # -------------------------------------------------------------

    dvdx[1:nx, :] = (
        v[1:, :]
        - v[:-1, :]
    ) / dx

    (
        dvdx[0, :],
        dvdx[-1, :],
    ) = _half_offset_wall_derivative(
        v,
        dx,
        axis=0,
    )

    # -------------------------------------------------------------
    # u_y at corners.
    # -------------------------------------------------------------

    dudy[:, 1:ny] = (
        u[:, 1:]
        - u[:, :-1]
    ) / dy

    (
        dudy[:, 0],
        dudy[:, -1],
    ) = _half_offset_wall_derivative(
        u,
        dy,
        axis=1,
    )

    return (
        dvdx
        - dudy
    )


def corner_to_center(
    corner,
):
    """Average the four surrounding corners to scalar centres."""

    corner = _as_float(
        corner
    )

    return (
        0.25
        * (
            corner[:-1, :-1]
            + corner[1:, :-1]
            + corner[:-1, 1:]
            + corner[1:, 1:]
        )
    )


# Backward-compatible name used by the periodic diagnostic design.
corner_to_scalar = corner_to_center


def relative_vorticity(
    u,
    v,
    dx,
    dy,
):
    """Relative vorticity reconstructed at scalar centres."""

    return corner_to_center(
        relative_vorticity_corner(
            u,
            v,
            dx,
            dy,
        )
    )

def signed_jacobian(
    D,
    theta,
    dx,
    dy,
    theta_trace=None,
):
    """Return the signed thickness-buoyancy Jacobian.

    J(D, theta) = D_x theta_y - D_y theta_x.
    """

    Dx, Dy = scalar_gradient(
        D,
        dx,
        dy,
    )

    if theta_trace is None:

        theta_x, theta_y = (
            scalar_gradient(
                theta,
                dx,
                dy,
            )
        )

    else:

        theta_x, theta_y = (
            scalar_gradient_with_trace(
                theta,
                dx,
                dy,
                theta_trace,
            )
        )

    return (
        Dx * theta_y
        - Dy * theta_x
    )

def misalignment_angle(
    D,
    theta,
    dx,
    dy,
    theta_trace=None,
    relative_tolerance=1.0e-10,
    absolute_tolerance=1.0e-14,
):
    """Angle between grad(D) and grad(theta).

    The returned angle lies in

        [0, pi].

    Locations where either gradient direction is numerically
    undefined are returned as NaN.
    """

    Dx, Dy = scalar_gradient(
        D,
        dx,
        dy,
    )

    if theta_trace is None:

        theta_x, theta_y = (
            scalar_gradient(
                theta,
                dx,
                dy,
            )
        )

    else:

        theta_x, theta_y = (
            scalar_gradient_with_trace(
                theta,
                dx,
                dy,
                theta_trace,
            )
        )

    mag_D = np.hypot(
        Dx,
        Dy,
    )

    mag_theta = np.hypot(
        theta_x,
        theta_y,
    )

    tol_D = max(
        float(
            absolute_tolerance
        ),
        float(
            relative_tolerance
        )
        * float(
            np.nanmax(
                mag_D
            )
        ),
    )

    tol_theta = max(
        float(
            absolute_tolerance
        ),
        float(
            relative_tolerance
        )
        * float(
            np.nanmax(
                mag_theta
            )
        ),
    )

    valid = (
        np.isfinite(
            mag_D
        )
        & np.isfinite(
            mag_theta
        )
        & (
            mag_D
            > tol_D
        )
        & (
            mag_theta
            > tol_theta
        )
    )

    angle = np.full(
        np.shape(D),
        np.nan,
        dtype=np.float64,
    )

    cosine = np.zeros_like(
        angle
    )

    cosine[valid] = np.clip(
        (
            Dx[valid]
            * theta_x[valid]
            + Dy[valid]
            * theta_y[valid]
        )
        / (
            mag_D[valid]
            * mag_theta[valid]
        ),
        -1.0,
        1.0,
    )

    angle[valid] = np.arccos(
        cosine[valid]
    )

    return angle


def pv_source(
    jacobian,
    D,
):
    """Theoretical TRSW PV source.

    S_q = J(D, theta) / (2 D).
    """

    D = _as_float(
        D
    )

    if (
        np.any(
            D <= 0.0
        )
        or not np.all(
            np.isfinite(D)
        )
    ):
        raise ValueError(
            "PV source requires "
            "positive finite D"
        )

    return (
        _as_float(
            jacobian
        )
        / (
            2.0 * D
        )
    )


def total_vorticity(
    zeta,
    f0,
    epsilon,
):
    """Return the nondimensional total vorticity.

    omega_a = f0 + epsilon * zeta.
    """

    return (
        float(f0)
        + float(epsilon)
        * _as_float(
            zeta
        )
    )


def potential_vorticity(
    total,
    D,
):
    """Return TRSW potential vorticity.

    q = (f0 + epsilon*zeta) / D.
    """

    D = _as_float(
        D
    )

    if (
        np.any(
            D <= 0.0
        )
        or not np.all(
            np.isfinite(D)
        )
    ):
        raise ValueError(
            "potential vorticity requires "
            "positive finite D"
        )

    return (
        _as_float(
            total
        )
        / D
    )
def material_advection(
    q,
    u,
    v,
    dx,
    dy,
):
    """Return the spatial part of the material derivative of q.

    Computes

        u_c q_x + v_c q_y

    at scalar centres.

    The q gradients use bounded second-order derivatives and therefore
    never wrap data from one physical wall to the opposite wall.
    """

    qx, qy = scalar_gradient(
        q,
        dx,
        dy,
    )

    uc = u_to_center(
        u
    )

    vc = v_to_center(
        v
    )

    return (
        uc * qx
        + vc * qy
    )