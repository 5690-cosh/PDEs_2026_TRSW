"""Initial conditions for the bounded solid-wall TRSW experiment suite.

The initializer constructs the frozen nine-case matrix selected in
``parameters.py``:

* S0/S1/S2 select a zero or positive centred Gaussian free surface.
* B0 selects uniform cold ambient buoyancy.
* B1/B2 select the same finite warm marine-heatwave filament, differing
  only in the cross-filament transition scale.

The geometric thermal boundary trace is represented separately by
``parameters.C_theta`` and ``parameters.C_gamma``. Cell-centred scalar
values are not projected or overwritten at the first/last rows or columns.
"""

import numpy as np

import parameters as p
from solid_wall_operators import enforce_impermeability


def normalised_double_tanh_window(
    coordinate,
    lower,
    upper,
    transition_scale,
):
    """Return a finite double-tanh window whose midpoint value is one.

    Parameters
    ----------
    coordinate : array_like or float
        Positions at which to evaluate the window.
    lower, upper : float
        Nominal edges of the interval, with ``lower < upper``.
    transition_scale : float
        Positive tanh transition scale.
    """
    coordinate = np.asarray(coordinate, dtype=float)
    lower = float(lower)
    upper = float(upper)
    transition_scale = float(transition_scale)

    if not np.isfinite(lower) or not np.isfinite(upper):
        raise ValueError("Double-tanh edges must be finite.")

    if not lower < upper:
        raise ValueError(
            "A double-tanh window requires lower < upper."
        )

    if (
        not np.isfinite(transition_scale)
        or transition_scale <= 0.0
    ):
        raise ValueError(
            "transition_scale must be positive and finite."
        )

    midpoint_value = np.tanh(
        (upper - lower) / (2.0 * transition_scale)
    )

    if (
        not np.isfinite(midpoint_value)
        or midpoint_value <= 0.0
    ):
        raise ValueError(
            "Invalid double-tanh midpoint normalisation."
        )

    window = (
        0.5
        * (
            np.tanh(
                (coordinate - lower) / transition_scale
            )
            - np.tanh(
                (coordinate - upper) / transition_scale
            )
        )
        / midpoint_value
    )

    return window


def filament_mask(
    x_coordinate=None,
    y_coordinate=None,
):
    """Construct the frozen finite two-dimensional filament mask.

    The filament is x-aligned, so the along-filament coordinate is x and
    the cross-filament coordinate is y. Each one-dimensional window is
    normalised analytically at its own midpoint; no grid-dependent maximum
    normalisation is used.
    """
    if not p.filament_active:
        if (
            x_coordinate is None
            and y_coordinate is None
        ):
            return np.zeros(
                (p.nx, p.ny),
                dtype=float,
            )

        x_coordinate = np.asarray(
            x_coordinate,
            dtype=float,
        )
        y_coordinate = np.asarray(
            y_coordinate,
            dtype=float,
        )

        return np.zeros(
            np.broadcast_shapes(
                x_coordinate.shape,
                y_coordinate.shape,
            )
        )

    if p.filament_delta_n is None:
        raise ValueError(
            "An active filament requires filament_delta_n."
        )

    if not np.isclose(
        p.filament_orientation,
        0.0,
        rtol=0.0,
        atol=0.0,
    ):
        raise ValueError(
            "The frozen experiment requires an x-aligned filament."
        )

    if x_coordinate is None:
        x_coordinate = p.xx

    if y_coordinate is None:
        y_coordinate = p.yy

    along_window = normalised_double_tanh_window(
        x_coordinate,
        p.filament_x1,
        p.filament_x2,
        p.filament_delta_s,
    )

    cross_window = normalised_double_tanh_window(
        y_coordinate,
        p.filament_y1,
        p.filament_y2,
        p.filament_delta_n,
    )

    mask = along_window * cross_window

    if not np.all(np.isfinite(mask)):
        raise ValueError(
            "Initial filament mask contains non-finite values."
        )

    if (
        np.any(mask < -1.0e-15)
        or np.any(mask > 1.0 + 1.0e-15)
    ):
        raise ValueError(
            "Initial filament mask must lie in [0, 1]."
        )

    return np.clip(mask, 0.0, 1.0)


def geometric_boundary_tail_max():
    """Return the maximum analytic filament mask on the geometric boundary."""
    if not p.filament_active:
        return 0.0

    west_east = max(
        float(
            filament_mask(
                p.x[0] - 0.5 * p.dx,
                p.filament_center_y,
            )
        ),
        float(
            filament_mask(
                p.x[-1] + 0.5 * p.dx,
                p.filament_center_y,
            )
        ),
    )

    south_north = max(
        float(
            filament_mask(
                p.filament_center_x,
                p.y[0] - 0.5 * p.dy,
            )
        ),
        float(
            filament_mask(
                p.filament_center_x,
                p.y[-1] + 0.5 * p.dy,
            )
        ),
    )

    return max(
        west_east,
        south_north,
    )


def nearest_scalar_centre_tail_max(mask=None):
    """Return the largest mask value on the outer scalar-centre ring."""
    if not p.filament_active:
        return 0.0

    if mask is None:
        mask = filament_mask()

    return max(
        float(np.max(mask[0, :])),
        float(np.max(mask[-1, :])),
        float(np.max(mask[:, 0])),
        float(np.max(mask[:, -1])),
    )


def initial_free_surface():
    """Construct S0, S1, or S2 using the frozen Gaussian convention."""
    if p.surface_mode == "S0":
        xi0 = np.zeros(
            (p.nx, p.ny),
            dtype=float,
        )
    else:
        radius_squared = (
            (p.xx - p.xi_center_x) ** 2
            + (p.yy - p.xi_center_y) ** 2
        )

        xi0 = p.xi_amplitude * np.exp(
            -radius_squared / p.xi_sigma**2
        )

    if xi0.shape != (p.nx, p.ny):
        raise ValueError(
            "Initial xi has the wrong cell-centred shape."
        )

    if not np.all(np.isfinite(xi0)):
        raise ValueError(
            "Initial xi contains non-finite values."
        )

    if (
        p.surface_mode == "S0"
        and not np.array_equal(
            xi0,
            np.zeros_like(xi0),
        )
    ):
        raise ValueError(
            "S0 must have xi0 exactly equal to zero."
        )

    return xi0


def initial_theta_rho(return_mask=False):
    """Construct the physical relative-density contrast at t=0.

    B0 is exactly uniform at ``theta_rho_ambient``. For B1/B2,

        theta_rho0 =
            theta_rho_ambient + delta_theta_rho * W_fil.
    """
    if not (
        p.theta_rho_mhw
        > p.theta_rho_ambient
        > 0.0
    ):
        raise ValueError(
            "Required ordering "
            "theta_rho_mhw > theta_rho_ambient > 0 failed."
        )

    if not (
        p.rho_mhw
        < p.rho_ambient
        < p.rho_ref
    ):
        raise ValueError(
            "Required ordering "
            "rho_mhw < rho_ambient < rho_ref failed."
        )

    mask = filament_mask()

    if p.buoyancy_mode == "B0":
        theta_rho0 = np.full(
            (p.nx, p.ny),
            p.theta_rho_ambient,
            dtype=float,
        )
    else:
        theta_rho0 = (
            p.theta_rho_ambient
            + p.delta_theta_rho * mask
        )

    if theta_rho0.shape != (p.nx, p.ny):
        raise ValueError(
            "Initial theta_rho has the wrong shape."
        )

    if not np.all(np.isfinite(theta_rho0)):
        raise ValueError(
            "Initial theta_rho contains non-finite values."
        )

    if (
        np.any(theta_rho0 <= 0.0)
        or np.any(theta_rho0 >= 1.0)
    ):
        raise ValueError(
            "Initial theta_rho must satisfy 0 < theta_rho < 1."
        )

    if (
        p.buoyancy_mode == "B0"
        and not np.array_equal(
            theta_rho0,
            np.full_like(
                theta_rho0,
                p.theta_rho_ambient,
            ),
        )
    ):
        raise ValueError(
            "B0 must be exactly uniform at theta_rho_ambient."
        )

    if return_mask:
        return theta_rho0, mask

    return theta_rho0


def thermal_initial_condition(theta_rho0=None):
    """Convert physical relative-density contrast to prognostic gamma."""
    if theta_rho0 is None:
        theta_rho0 = initial_theta_rho()

    theta_rho0 = np.asarray(
        theta_rho0,
        dtype=float,
    )

    theta0 = theta_rho0 / p.Fr**2
    gamma0 = np.sqrt(theta0)

    if not np.all(np.isfinite(theta0)):
        raise ValueError(
            "Initial theta contains non-finite values."
        )

    if not np.all(np.isfinite(gamma0)):
        raise ValueError(
            "Initial gamma contains non-finite values."
        )

    if np.any(theta0 <= 0.0):
        raise ValueError(
            "Initial theta must be strictly positive."
        )

    if np.any(gamma0 < 0.0):
        raise ValueError(
            "Initial gamma must be non-negative."
        )

    return gamma0


def init():
    """Initialize retained record zero and return a preflight audit."""
    # Initial staggered velocity, including exact no-normal-flow walls.
    u0 = np.zeros(
        (p.nx + 1, p.ny),
        dtype=float,
    )
    v0 = np.zeros(
        (p.nx, p.ny + 1),
        dtype=float,
    )

    u0, v0 = enforce_impermeability(
        u0,
        v0,
        copy=False,
    )

    # Scalar initial conditions.
    xi0 = initial_free_surface()
    D0 = p.D_ref + xi0

    theta_rho0, mask = initial_theta_rho(
        return_mask=True
    )

    theta0 = theta_rho0 / p.Fr**2
    gamma0 = thermal_initial_condition(
        theta_rho0
    )

    if (
        not np.all(np.isfinite(D0))
        or np.any(D0 <= 0.0)
    ):
        raise ValueError(
            "Initial total thickness D must be finite and positive."
        )

    # Check the exact analytic centre independently of whether an even
    # cell-centred grid contains x = y = 0 as a scalar location.
    if p.filament_active:
        centre_mask = float(
            filament_mask(
                p.filament_center_x,
                p.filament_center_y,
            )
        )

        centre_theta_rho = (
            p.theta_rho_ambient
            + p.delta_theta_rho * centre_mask
        )

        if not np.isclose(
            centre_mask,
            1.0,
            rtol=0.0,
            atol=1.0e-14,
        ):
            raise ValueError(
                "The normalised filament mask is not one "
                "at its centre."
            )

        if not np.isclose(
            centre_theta_rho,
            p.theta_rho_mhw,
            rtol=0.0,
            atol=1.0e-14,
        ):
            raise ValueError(
                "The analytic filament centre does not reach "
                "theta_rho_mhw."
            )
    else:
        centre_mask = 0.0
        centre_theta_rho = float(
            p.theta_rho_ambient
        )

    boundary_tail = geometric_boundary_tail_max()

    if boundary_tail > p.tau_tail:
        raise ValueError(
            "The analytic filament fails the geometric-boundary "
            "tail test: "
            f"{boundary_tail:.8e} > {p.tau_tail:.8e}."
        )

    if not np.isclose(
        boundary_tail,
        float(p.boundary_tail_max),
        rtol=1.0e-12,
        atol=1.0e-15,
    ):
        raise ValueError(
            "Initializer and parameters.py disagree on the "
            "boundary-tail audit."
        )

    if not np.isclose(
        p.C_theta,
        p.theta_rho_ambient / p.Fr**2,
    ):
        raise ValueError(
            "C_theta is inconsistent with the cold ambient boundary trace."
        )

    if not np.isclose(
        p.C_gamma**2,
        p.C_theta,
        rtol=0.0,
        atol=1.0e-14,
    ):
        raise ValueError(
            "C_gamma and C_theta are inconsistent."
        )

    # Write only retained output record zero. No scalar boundary
    # projection is applied to xi0 or gamma0.
    p.u[:, :, 0] = u0
    p.v[:, :, 0] = v0
    p.xi[:, :, 0] = xi0
    p.gamma[:, :, 0] = gamma0

    if not (
        np.all(p.u[0, :, 0] == 0.0)
        and np.all(p.u[-1, :, 0] == 0.0)
        and np.all(p.v[:, 0, 0] == 0.0)
        and np.all(p.v[:, -1, 0] == 0.0)
    ):
        raise ValueError(
            "Initial no-normal-flow boundary enforcement failed."
        )

    nearest_tail = nearest_scalar_centre_tail_max(
        mask
    )

    audit = {
        "case_id": p.case_id,
        "surface_mode": p.surface_mode,
        "buoyancy_mode": p.buoyancy_mode,
        "u_shape": tuple(u0.shape),
        "v_shape": tuple(v0.shape),
        "scalar_shape": tuple(xi0.shape),
        "xi_min": float(np.min(xi0)),
        "xi_max": float(np.max(xi0)),
        "D_min": float(np.min(D0)),
        "D_max": float(np.max(D0)),
        "theta_rho_min": float(
            np.min(theta_rho0)
        ),
        "theta_rho_max": float(
            np.max(theta_rho0)
        ),
        "theta_min": float(np.min(theta0)),
        "theta_max": float(np.max(theta0)),
        "gamma_min": float(np.min(gamma0)),
        "gamma_max": float(np.max(gamma0)),
        "analytic_centre_mask": centre_mask,
        "analytic_centre_theta_rho": float(
            centre_theta_rho
        ),
        "geometric_boundary_tail_max": float(
            boundary_tail
        ),
        "nearest_scalar_centre_tail_max": float(
            nearest_tail
        ),
        "boundary_theta_rho_departure_max": float(
            p.delta_theta_rho * boundary_tail
        ),
        "wall_normal_velocity_max": 0.0,
    }

    return audit