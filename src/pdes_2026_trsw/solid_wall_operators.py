
"""Bounded Arakawa C-grid operators for the solid-wall TRSW model.

Grid locations
--------------
Scalar fields have shape ``(nx, ny)`` at cell centres; ``u`` has shape
``(nx + 1, ny)`` on x faces; ``v`` has shape ``(nx, ny + 1)`` on y faces;
and native relative vorticity has shape ``(nx + 1, ny + 1)`` at corners.

No operator uses periodic wrapping, ghost values from the opposite wall, or
``numpy.roll``.  Exact impermeability constrains the physical wall-normal
velocity faces.  A prescribed thermal trace is a separate connected scalar
boundary value and never overwrites cell-centred scalar data.
"""

import numpy as np


def _as_float_array(array):
    """Return *array* as floating-point NumPy data."""
    return np.asarray(array, dtype=float)


def _validate_positive_spacing(spacing, name):
    """Return finite positive grid spacing as ``float``."""
    spacing = float(spacing)
    if not np.isfinite(spacing):
        raise ValueError(f"{name} must be finite.")
    if spacing <= 0.0:
        raise ValueError(f"{name} must be positive.")
    return spacing


def _validate_scalar_field(field, name="scalar field"):
    """Validate a two-dimensional cell-centred field with at least 3x3 cells."""
    field = _as_float_array(field)
    if field.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional.")
    if field.shape[0] < 3 or field.shape[1] < 3:
        raise ValueError(f"{name} must contain at least 3 x 3 cells.")
    return field


def _validate_connected_trace(trace):
    """Validate the frozen model's single connected geometric scalar trace."""
    trace_array = np.asarray(trace, dtype=float)
    if trace_array.ndim != 0:
        raise ValueError(
            "The connected thermal trace must be one scalar value."
        )
    trace_value = float(trace_array)
    if not np.isfinite(trace_value):
        raise ValueError("The connected thermal trace must be finite.")
    return trace_value


def _bounded_derivative(field, spacing, axis):
    """Differentiate without wrapping: centred interior, one-sided boundaries."""
    field = _as_float_array(field)
    spacing = _validate_positive_spacing(spacing, "spacing")
    if field.shape[axis] < 3:
        raise ValueError(
            "At least three points are required along the differentiated axis."
        )

    result = np.empty_like(field)
    slices = [slice(None)] * field.ndim

    centre = slices.copy()
    plus = slices.copy()
    minus = slices.copy()

    centre[axis] = slice(1, -1)
    plus[axis] = slice(2, None)
    minus[axis] = slice(None, -2)

    result[tuple(centre)] = (
        field[tuple(plus)] - field[tuple(minus)]
    ) / (2.0 * spacing)

    index_0 = slices.copy()
    index_1 = slices.copy()
    index_2 = slices.copy()

    index_0[axis] = 0
    index_1[axis] = 1
    index_2[axis] = 2

    result[tuple(index_0)] = (
        -3.0 * field[tuple(index_0)]
        + 4.0 * field[tuple(index_1)]
        - field[tuple(index_2)]
    ) / (2.0 * spacing)

    index_0[axis] = -1
    index_1[axis] = -2
    index_2[axis] = -3

    result[tuple(index_0)] = (
        3.0 * field[tuple(index_0)]
        - 4.0 * field[tuple(index_1)]
        + field[tuple(index_2)]
    ) / (2.0 * spacing)

    return result


def scalar_gradient(field, dx, dy):
    """Return bounded generic scalar derivatives at cell centres."""
    field = _validate_scalar_field(field)
    dx = _validate_positive_spacing(dx, "dx")
    dy = _validate_positive_spacing(dy, "dy")

    return (
        _bounded_derivative(field, dx, axis=0),
        _bounded_derivative(field, dy, axis=1),
    )


def scalar_gradient_with_trace(field, dx, dy, trace):
    """Return a cell-centred scalar gradient using one fixed wall trace.

    Interior derivatives are centred.  At centres half a cell from a wall,
    the second-order closure uses that wall's geometric trace; for example,

        west df/dx = (-4*C/3 + f[0] + f[1]/3)/dx.

    This permits a nonzero normal derivative and is not a Neumann condition.
    """
    field = _validate_scalar_field(field)
    dx = _validate_positive_spacing(dx, "dx")
    dy = _validate_positive_spacing(dy, "dy")
    trace = _validate_connected_trace(trace)

    dfield_dx, dfield_dy = scalar_gradient(field, dx, dy)

    dfield_dx[0, :] = (
        -4.0 * trace / 3.0
        + field[0, :]
        + field[1, :] / 3.0
    ) / dx

    dfield_dx[-1, :] = (
        4.0 * trace / 3.0
        - field[-1, :]
        - field[-2, :] / 3.0
    ) / dx

    dfield_dy[:, 0] = (
        -4.0 * trace / 3.0
        + field[:, 0]
        + field[:, 1] / 3.0
    ) / dy

    dfield_dy[:, -1] = (
        4.0 * trace / 3.0
        - field[:, -1]
        - field[:, -2] / 3.0
    ) / dy

    return dfield_dx, dfield_dy


def scalar_to_u(field, trace=None):
    """Interpolate scalar ``(nx, ny)`` to u faces ``(nx+1, ny)``.

    Interior faces use arithmetic means.  A supplied trace sets both physical
    x-wall faces.  Without a trace, outer placeholders copy the nearest scalar
    centre; constrained wall-normal momentum equations do not use them.
    """
    field = _validate_scalar_field(field)
    nx, ny = field.shape

    result = np.empty((nx + 1, ny), dtype=float)
    result[1:nx, :] = 0.5 * (field[:-1, :] + field[1:, :])

    if trace is None:
        result[0, :] = field[0, :]
        result[-1, :] = field[-1, :]
    else:
        trace = _validate_connected_trace(trace)
        result[0, :] = trace
        result[-1, :] = trace

    return result


def scalar_to_v(field, trace=None):
    """Interpolate scalar ``(nx, ny)`` to v faces ``(nx, ny+1)``."""
    field = _validate_scalar_field(field)
    nx, ny = field.shape

    result = np.empty((nx, ny + 1), dtype=float)
    result[:, 1:ny] = 0.5 * (field[:, :-1] + field[:, 1:])

    if trace is None:
        result[:, 0] = field[:, 0]
        result[:, -1] = field[:, -1]
    else:
        trace = _validate_connected_trace(trace)
        result[:, 0] = trace
        result[:, -1] = trace

    return result


def u_to_center(u):
    """Interpolate bounded u-face velocity to scalar centres."""
    u = _as_float_array(u)
    if u.ndim != 2:
        raise ValueError("u must be two-dimensional.")

    return 0.5 * (u[:-1, :] + u[1:, :])


def v_to_center(v):
    """Interpolate bounded v-face velocity to scalar centres."""
    v = _as_float_array(v)
    if v.ndim != 2:
        raise ValueError("v must be two-dimensional.")

    return 0.5 * (v[:, :-1] + v[:, 1:])


def v_to_u(v):
    """Four-point interpolate v to active u faces.

    Active u faces use the standard four-point bilinear C-grid average.
    West/east wall-normal u faces are constrained, so their cross-velocity
    entries are unused zero placeholders.
    """
    v = _as_float_array(v)
    if v.ndim != 2:
        raise ValueError("v must be two-dimensional.")

    nx = v.shape[0]
    ny = v.shape[1] - 1

    if ny < 1:
        raise ValueError("Invalid v-grid shape.")

    result = np.zeros((nx + 1, ny), dtype=float)

    result[1:nx, :] = 0.25 * (
        v[:-1, :-1]
        + v[:-1, 1:]
        + v[1:, :-1]
        + v[1:, 1:]
    )

    return result


def u_to_v(u):
    """Four-point interpolate u to active v faces.

    Active v faces use the standard four-point bilinear C-grid average.
    South/north wall-normal v faces are constrained, so their cross-velocity
    entries are unused zero placeholders.
    """
    u = _as_float_array(u)
    if u.ndim != 2:
        raise ValueError("u must be two-dimensional.")

    nx = u.shape[0] - 1
    ny = u.shape[1]

    if nx < 1:
        raise ValueError("Invalid u-grid shape.")

    result = np.zeros((nx, ny + 1), dtype=float)

    result[:, 1:ny] = 0.25 * (
        u[:-1, :-1]
        + u[1:, :-1]
        + u[:-1, 1:]
        + u[1:, 1:]
    )

    return result


def ddx_u(u, dx):
    """Return du/dx at u faces; constrained west/east entries are zero."""
    u = _as_float_array(u)
    dx = _validate_positive_spacing(dx, "dx")

    if u.ndim != 2:
        raise ValueError("u must be two-dimensional.")
    if u.shape[0] < 3:
        raise ValueError("u requires at least three x faces.")

    result = np.zeros_like(u)
    result[1:-1, :] = (u[2:, :] - u[:-2, :]) / (2.0 * dx)

    return result


def ddy_u(u, dy):
    """Return du/dy at u faces with bounded one-sided y closures."""
    u = _as_float_array(u)
    dy = _validate_positive_spacing(dy, "dy")

    if u.ndim != 2:
        raise ValueError("u must be two-dimensional.")

    return _bounded_derivative(u, dy, axis=1)


def ddx_v(v, dx):
    """Return dv/dx at v faces with bounded one-sided x closures."""
    v = _as_float_array(v)
    dx = _validate_positive_spacing(dx, "dx")

    if v.ndim != 2:
        raise ValueError("v must be two-dimensional.")

    return _bounded_derivative(v, dx, axis=0)


def ddy_v(v, dy):
    """Return dv/dy at v faces; constrained south/north entries are zero."""
    v = _as_float_array(v)
    dy = _validate_positive_spacing(dy, "dy")

    if v.ndim != 2:
        raise ValueError("v must be two-dimensional.")
    if v.shape[1] < 3:
        raise ValueError("v requires at least three y faces.")

    result = np.zeros_like(v)
    result[:, 1:-1] = (v[:, 2:] - v[:, :-2]) / (2.0 * dy)

    return result


def scalar_normal_gradient_to_u(field, dx):
    """Return scalar x-gradient on active u faces.

    The west/east entries are unused zero placeholders for constrained
    wall-normal momentum degrees of freedom.
    """
    field = _validate_scalar_field(field)
    dx = _validate_positive_spacing(dx, "dx")
    nx, ny = field.shape

    result = np.zeros((nx + 1, ny), dtype=float)
    result[1:nx, :] = (field[1:, :] - field[:-1, :]) / dx

    return result


def scalar_normal_gradient_to_v(field, dy):
    """Return scalar y-gradient on active v faces.

    The south/north entries are unused zero placeholders for constrained
    wall-normal momentum degrees of freedom.
    """
    field = _validate_scalar_field(field)
    dy = _validate_positive_spacing(dy, "dy")
    nx, ny = field.shape

    result = np.zeros((nx, ny + 1), dtype=float)
    result[:, 1:ny] = (field[:, 1:] - field[:, :-1]) / dy

    return result


def enforce_impermeability(u, v, copy=True):
    """Enforce exact no-normal-flow wall conditions.

    Sets

        u[0, :] = u[-1, :] = 0
        v[:, 0] = v[:, -1] = 0

    Tangential velocity is unchanged.  With ``copy=False`` the supplied
    arrays are modified in place and returned, matching ``initializer.py``.
    """
    if copy:
        u_out = _as_float_array(u).copy()
        v_out = _as_float_array(v).copy()
    else:
        u_out = u
        v_out = v

    if np.ndim(u_out) != 2:
        raise ValueError("u must be two-dimensional.")
    if np.ndim(v_out) != 2:
        raise ValueError("v must be two-dimensional.")

    u_out[0, :] = 0.0
    u_out[-1, :] = 0.0
    v_out[:, 0] = 0.0
    v_out[:, -1] = 0.0

    return u_out, v_out


def flux_divergence(flux_x, flux_y, dx, dy):
    """Return conservative divergence of shared C-grid face fluxes.

    ``flux_x`` has shape ``(nx+1, ny)``, ``flux_y`` has shape
    ``(nx, ny+1)``, and the returned divergence has shape ``(nx, ny)``.
    With zero physical wall fluxes its domain integral telescopes to roundoff.
    """
    flux_x = _as_float_array(flux_x)
    flux_y = _as_float_array(flux_y)
    dx = _validate_positive_spacing(dx, "dx")
    dy = _validate_positive_spacing(dy, "dy")

    if flux_x.ndim != 2 or flux_y.ndim != 2:
        raise ValueError("Flux arrays must be two-dimensional.")
    if flux_x.shape[0] != flux_y.shape[0] + 1:
        raise ValueError(
            "flux_x and flux_y have incompatible x dimensions."
        )
    if flux_y.shape[1] != flux_x.shape[1] + 1:
        raise ValueError(
            "flux_x and flux_y have incompatible y dimensions."
        )

    return (
        (flux_x[1:, :] - flux_x[:-1, :]) / dx
        + (flux_y[:, 1:] - flux_y[:, :-1]) / dy
    )


def _half_cell_boundary_derivatives(field, spacing, axis):
    """Return second-order geometric-wall derivatives from same-side data."""
    field = _as_float_array(field)
    spacing = _validate_positive_spacing(spacing, "spacing")

    if field.shape[axis] < 3:
        raise ValueError(
            "At least three same-side interior values are required."
        )

    slices = [slice(None)] * field.ndim
    index_0 = slices.copy()
    index_1 = slices.copy()
    index_2 = slices.copy()

    index_0[axis] = 0
    index_1[axis] = 1
    index_2[axis] = 2

    lower = (
        -2.0 * field[tuple(index_0)]
        + 3.0 * field[tuple(index_1)]
        - field[tuple(index_2)]
    ) / spacing

    index_0[axis] = -1
    index_1[axis] = -2
    index_2[axis] = -3

    upper = (
        2.0 * field[tuple(index_0)]
        - 3.0 * field[tuple(index_1)]
        + field[tuple(index_2)]
    ) / spacing

    return lower, upper


def relative_vorticity_corner(u, v, dx, dy):
    """Return native corner vorticity ``dv/dx - du/dy`` without wrapping."""
    u = _as_float_array(u)
    v = _as_float_array(v)
    dx = _validate_positive_spacing(dx, "dx")
    dy = _validate_positive_spacing(dy, "dy")

    if u.ndim != 2 or v.ndim != 2:
        raise ValueError("u and v must be two-dimensional.")

    nx = u.shape[0] - 1
    ny = v.shape[1] - 1

    if u.shape != (nx + 1, ny):
        raise ValueError("Invalid u-grid shape.")
    if v.shape != (nx, ny + 1):
        raise ValueError("Invalid v-grid shape.")
    if nx < 3 or ny < 3:
        raise ValueError("At least 3 x 3 scalar cells are required.")

    dv_dx = np.empty((nx + 1, ny + 1), dtype=float)
    dv_dx[1:nx, :] = (v[1:, :] - v[:-1, :]) / dx
    dv_dx[0, :], dv_dx[-1, :] = _half_cell_boundary_derivatives(
        v,
        dx,
        axis=0,
    )

    du_dy = np.empty((nx + 1, ny + 1), dtype=float)
    du_dy[:, 1:ny] = (u[:, 1:] - u[:, :-1]) / dy
    du_dy[:, 0], du_dy[:, -1] = _half_cell_boundary_derivatives(
        u,
        dy,
        axis=1,
    )

    return dv_dx - du_dy


def corner_to_center(corner_field):
    """Average a corner field to scalar centres."""
    corner_field = _as_float_array(corner_field)

    if corner_field.ndim != 2:
        raise ValueError("corner_field must be two-dimensional.")
    if corner_field.shape[0] < 2 or corner_field.shape[1] < 2:
        raise ValueError("corner_field is too small.")

    return 0.25 * (
        corner_field[:-1, :-1]
        + corner_field[1:, :-1]
        + corner_field[:-1, 1:]
        + corner_field[1:, 1:]
    )


corner_to_scalar = corner_to_center


def relative_vorticity(u, v, dx, dy):
    """Return scalar-centred relative vorticity via native corner curl."""
    return corner_to_center(
        relative_vorticity_corner(u, v, dx, dy)
    )


def signed_jacobian(D, theta, dx, dy, theta_trace):
    """Return ``D_x*theta_y - D_y*theta_x`` at scalar centres."""
    D = _validate_scalar_field(D, "D")
    theta = _validate_scalar_field(theta, "theta")

    if D.shape != theta.shape:
        raise ValueError("D and theta must have the same shape.")

    D_x, D_y = scalar_gradient(D, dx, dy)
    theta_x, theta_y = scalar_gradient_with_trace(
        theta,
        dx,
        dy,
        theta_trace,
    )

    return D_x * theta_y - D_y * theta_x


def misalignment_angle(
    D,
    theta,
    dx,
    dy,
    theta_trace,
    relative_tolerance=1.0e-10,
    absolute_tolerance=1.0e-14,
):
    """Return the angle in ``[0, pi]`` between grad(D) and grad(theta).

    Locations where either gradient is below its scale-aware tolerance are
    returned as NaN.
    """
    D = _validate_scalar_field(D, "D")
    theta = _validate_scalar_field(theta, "theta")

    if D.shape != theta.shape:
        raise ValueError("D and theta must have the same shape.")

    D_x, D_y = scalar_gradient(D, dx, dy)
    theta_x, theta_y = scalar_gradient_with_trace(
        theta,
        dx,
        dy,
        theta_trace,
    )

    D_magnitude = np.hypot(D_x, D_y)
    theta_magnitude = np.hypot(theta_x, theta_y)

    D_tolerance = max(
        float(absolute_tolerance),
        float(relative_tolerance) * float(np.nanmax(D_magnitude)),
    )
    theta_tolerance = max(
        float(absolute_tolerance),
        float(relative_tolerance) * float(np.nanmax(theta_magnitude)),
    )

    valid = (
        np.isfinite(D_magnitude)
        & np.isfinite(theta_magnitude)
        & (D_magnitude > D_tolerance)
        & (theta_magnitude > theta_tolerance)
    )

    angle = np.full(D.shape, np.nan, dtype=float)
    cosine = np.zeros(D.shape, dtype=float)

    cosine[valid] = (
        D_x[valid] * theta_x[valid]
        + D_y[valid] * theta_y[valid]
    ) / (
        D_magnitude[valid] * theta_magnitude[valid]
    )

    cosine[valid] = np.clip(cosine[valid], -1.0, 1.0)
    angle[valid] = np.arccos(cosine[valid])

    return angle


def total_vorticity(zeta, f0, epsilon):
    """Return nondimensional total vorticity ``f0 + epsilon*zeta``."""
    zeta = _as_float_array(zeta)
    return float(f0) + float(epsilon) * zeta


def potential_vorticity(total, D):
    """Return ``q = total_vorticity/D`` for strictly positive D."""
    total = _as_float_array(total)
    D = _as_float_array(D)

    if total.shape != D.shape:
        raise ValueError(
            "total vorticity and D must have the same shape."
        )
    if not np.all(np.isfinite(D)):
        raise ValueError("D contains non-finite values.")
    if np.any(D <= 0.0):
        raise ValueError("D must be strictly positive.")

    return total / D


def pv_source(jacobian, D):
    """Return the frozen theoretical TRSW PV source ``J(D,theta)/(2*D)``."""
    jacobian = _as_float_array(jacobian)
    D = _as_float_array(D)

    if jacobian.shape != D.shape:
        raise ValueError("jacobian and D must have the same shape.")
    if np.any(D <= 0.0):
        raise ValueError("D must be strictly positive.")

    return jacobian / (2.0 * D)


def material_advection(scalar, u, v, dx, dy, trace=None):
    """Return ``u_c*scalar_x + v_c*scalar_y`` at scalar centres."""
    scalar = _validate_scalar_field(scalar)

    if trace is None:
        scalar_x, scalar_y = scalar_gradient(
            scalar,
            dx,
            dy,
        )
    else:
        scalar_x, scalar_y = scalar_gradient_with_trace(
            scalar,
            dx,
            dy,
            trace,
        )

    u_center = u_to_center(u)
    v_center = v_to_center(v)

    if u_center.shape != scalar.shape:
        raise ValueError("u is incompatible with the scalar grid.")
    if v_center.shape != scalar.shape:
        raise ValueError("v is incompatible with the scalar grid.")

    return (
        u_center * scalar_x
        + v_center * scalar_y
    )