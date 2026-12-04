
"""
Diagnostics for the bounded solid-wall TRSW model.

All two-dimensional inputs use internal (x, y) ordering.

The frozen solid-wall design is preserved:

    D = D_ref + xi

    theta = gamma**2

    theta_rho = Fr**2 * theta

    rho = rho_ref * (1 - theta_rho)

    zeta = v_x - u_y

    total_vorticity = f0 + epsilon * zeta

    q = total_vorticity / D

    J(D, theta) =
        D_x * theta_y
        - D_y * theta_x

    pv_source =
        J(D, theta) / (2 * D)

Gradient contract
-----------------
D uses the generic bounded scalar gradient.

theta uses the fixed connected geometric thermal trace C_theta.

Energy contract
---------------
The frozen-design diagnostic energy is

    E =
        1/2 integral [
            epsilon * D * (u_c**2 + v_c**2)
            + gamma**2 * D**2
        ] dA

where u_c and v_c are scalar-centred velocities obtained only from
adjacent bounded C-grid faces.

No additional physical terms are introduced.
"""

from __future__ import annotations

import numpy as np

import parameters as p

from solid_wall_operators import (
    scalar_gradient as _generic_scalar_gradient,
    scalar_gradient_with_trace as _thermal_scalar_gradient,
    relative_vorticity as _relative_vorticity,
    total_vorticity as _total_vorticity,
    potential_vorticity as _potential_vorticity,
    pv_source as _pv_source,
    material_advection,
    u_to_center,
    v_to_center,
)


# =====================================================================
# Grid-spacing helper
# =====================================================================


def _spacing(
    dx=None,
    dy=None,
):
    """
    Return the requested grid spacing or the model defaults.
    """

    return (
        float(
            p.dx
            if dx is None
            else dx
        ),
        float(
            p.dy
            if dy is None
            else dy
        ),
    )


# =====================================================================
# Generic bounded scalar gradient
# =====================================================================


def scalar_gradient(
    field,
    dx=None,
    dy=None,
):
    """
    Return the generic bounded gradient of a scalar-centred field.

    No physical scalar boundary trace is invented.

    This is the authoritative gradient operator for D.
    """

    dx, dy = (
        _spacing(
            dx,
            dy,
        )
    )

    return (
        _generic_scalar_gradient(
            np.asarray(
                field,
                dtype=float,
            ),
            dx,
            dy,
        )
    )


# =====================================================================
# Fixed-trace thermal gradient
# =====================================================================


def thermal_scalar_gradient(
    field,
    trace=None,
    dx=None,
    dy=None,
):
    """
    Return the bounded thermal gradient using one connected trace.

    If `trace` is omitted, parameters.C_theta is used.

    This is the authoritative gradient operator for theta.
    """

    dx, dy = (
        _spacing(
            dx,
            dy,
        )
    )

    if trace is None:

        trace = p.C_theta

    return (
        _thermal_scalar_gradient(
            np.asarray(
                field,
                dtype=float,
            ),
            dx,
            dy,
            float(
                trace
            ),
        )
    )


# =====================================================================
# Thermodynamic fields
# =====================================================================


def thermodynamic_fields(
    gamma,
    Fr=None,
    rho_ref=None,
):
    """
    Diagnose theta, theta_rho, and rho from gamma.

    Definitions
    -----------
    theta =
        gamma**2

    theta_rho =
        Fr**2 * theta

    rho =
        rho_ref * (1 - theta_rho)
    """

    gamma = np.asarray(
        gamma,
        dtype=float,
    )

    if Fr is None:

        Fr = p.Fr

    if rho_ref is None:

        rho_ref = p.rho_ref

    Fr = float(
        Fr
    )

    rho_ref = float(
        rho_ref
    )

    if (
        Fr <= 0.0
        or not np.isfinite(
            Fr
        )
    ):

        raise ValueError(
            "Fr must be positive and finite."
        )

    if (
        rho_ref <= 0.0
        or not np.isfinite(
            rho_ref
        )
    ):

        raise ValueError(
            "rho_ref must be positive and finite."
        )

    if not np.all(
        np.isfinite(
            gamma
        )
    ):

        raise ValueError(
            "gamma contains non-finite values."
        )

    theta = (
        gamma**2
    )

    theta_rho = (
        Fr**2
        * theta
    )

    rho = (
        rho_ref
        * (
            1.0
            - theta_rho
        )
    )

    return (
        theta,
        theta_rho,
        rho,
    )


# =====================================================================
# Total thickness
# =====================================================================


def thickness(
    xi,
    D_ref=None,
    require_positive=True,
):
    """
    Diagnose total active-layer thickness.

    D =
        D_ref + xi
    """

    if D_ref is None:

        D_ref = p.D_ref

    D = (
        float(
            D_ref
        )
        + np.asarray(
            xi,
            dtype=float,
        )
    )

    if not np.all(
        np.isfinite(
            D
        )
    ):

        raise ValueError(
            "D contains non-finite values."
        )

    if (
        require_positive
        and np.any(
            D <= 0.0
        )
    ):

        raise ValueError(
            "D must be positive everywhere."
        )

    return D


# =====================================================================
# Thickness and thermal gradient diagnostics
# =====================================================================


def gradient_fields(
    D,
    theta,
    dx=None,
    dy=None,
    theta_trace=None,
):
    """
    Return the frozen-design gradient components and magnitudes.

    Returned fields
    ---------------
    D_x
        x component of grad(D).

    D_y
        y component of grad(D).

    grad_D_magnitude
        |grad(D)|.

    theta_x
        x component of grad(theta).

    theta_y
        y component of grad(theta).

    grad_theta_magnitude
        |grad(theta)|.

    Numerical contract
    ------------------
    D uses the generic bounded scalar gradient.

    theta uses the fixed connected geometric thermal trace C_theta,
    unless an explicit scalar `theta_trace` is supplied.
    """

    D = np.asarray(
        D,
        dtype=float,
    )

    theta = np.asarray(
        theta,
        dtype=float,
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
        thermal_scalar_gradient(
            theta,
            theta_trace,
            dx,
            dy,
        )
    )

    return {
        "D_x": D_x,
        "D_y": D_y,
        "grad_D_magnitude": (
            np.hypot(
                D_x,
                D_y,
            )
        ),
        "theta_x": theta_x,
        "theta_y": theta_y,
        "grad_theta_magnitude": (
            np.hypot(
                theta_x,
                theta_y,
            )
        ),
    }


# =====================================================================
# Thickness-buoyancy Jacobian
# =====================================================================


def signed_jacobian(
    D,
    theta,
    dx=None,
    dy=None,
    theta_trace=None,
):
    """
    Diagnose

        J(D, theta)
            =
            D_x * theta_y
            - D_y * theta_x.

    The same gradient operators used by the saved gradient diagnostics
    are used here.
    """

    gradients = (
        gradient_fields(
            D,
            theta,
            dx,
            dy,
            theta_trace,
        )
    )

    return (
        gradients[
            "D_x"
        ]
        * gradients[
            "theta_y"
        ]
        - gradients[
            "D_y"
        ]
        * gradients[
            "theta_x"
        ]
    )


# =====================================================================
# Gradient misalignment
# =====================================================================


def misalignment_angle(
    D,
    theta,
    dx=None,
    dy=None,
    theta_trace=None,
    relative_tolerance=None,
    absolute_tolerance=None,
):
    """
    Diagnose the angle between grad(D) and grad(theta).

    The result lies in

        0 <= alpha <= pi.

    Where either gradient magnitude is below the scale-aware tolerance,
    NaN is returned.
    """

    gradients = (
        gradient_fields(
            D,
            theta,
            dx,
            dy,
            theta_trace,
        )
    )

    D_x = gradients[
        "D_x"
    ]

    D_y = gradients[
        "D_y"
    ]

    theta_x = gradients[
        "theta_x"
    ]

    theta_y = gradients[
        "theta_y"
    ]

    D_magnitude = gradients[
        "grad_D_magnitude"
    ]

    theta_magnitude = gradients[
        "grad_theta_magnitude"
    ]

    if relative_tolerance is None:

        relative_tolerance = (
            p.diagnostic_gradient_relative_tolerance
        )

    if absolute_tolerance is None:

        absolute_tolerance = (
            p.diagnostic_gradient_absolute_tolerance
        )

    relative_tolerance = float(
        relative_tolerance
    )

    absolute_tolerance = float(
        absolute_tolerance
    )

    D_scale = (
        float(
            np.nanmax(
                D_magnitude
            )
        )
        if D_magnitude.size
        else 0.0
    )

    theta_scale = (
        float(
            np.nanmax(
                theta_magnitude
            )
        )
        if theta_magnitude.size
        else 0.0
    )

    D_tolerance = max(
        absolute_tolerance,
        relative_tolerance
        * D_scale,
    )

    theta_tolerance = max(
        absolute_tolerance,
        relative_tolerance
        * theta_scale,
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

    angle[
        valid
    ] = np.arccos(
        np.clip(
            cosine[
                valid
            ],
            -1.0,
            1.0,
        )
    )

    return angle


# =====================================================================
# Relative vorticity
# =====================================================================


def relative_vorticity(
    u,
    v,
    dx=None,
    dy=None,
):
    """
    Return scalar-centred bounded relative vorticity.

    Native curl is evaluated by the frozen bounded C-grid operator.
    """

    dx, dy = (
        _spacing(
            dx,
            dy,
        )
    )

    return (
        _relative_vorticity(
            u,
            v,
            dx,
            dy,
        )
    )


# =====================================================================
# Total vorticity
# =====================================================================


def total_vorticity(
    zeta,
    f0=None,
    epsilon=None,
):
    """
    Return

        f0 + epsilon * zeta.
    """

    if f0 is None:

        f0 = p.f0

    if epsilon is None:

        epsilon = p.epsilon

    return (
        _total_vorticity(
            zeta,
            float(
                f0
            ),
            float(
                epsilon
            ),
        )
    )


# =====================================================================
# Potential vorticity
# =====================================================================


def potential_vorticity(
    total,
    D,
):
    """
    Return

        q = total_vorticity / D.
    """

    return (
        _potential_vorticity(
            total,
            D,
        )
    )


# =====================================================================
# Theoretical PV source
# =====================================================================


def pv_source(
    jacobian,
    D,
):
    """
    Return

        J(D, theta) / (2 D).
    """

    return (
        _pv_source(
            jacobian,
            D,
        )
    )


# =====================================================================
# Frozen-design energy diagnostic
# =====================================================================


def energy_components(
    u,
    v,
    D,
    gamma,
    dx=None,
    dy=None,
    epsilon=None,
):
    """
    Return kinetic, thermal/potential, and total energy.

    The frozen-design diagnostic is

        E =
            1/2 integral [
                epsilon * D * (u_c**2 + v_c**2)
                + gamma**2 * D**2
            ] dA.

    The decomposition is

        E_K =
            1/2 integral [
                epsilon * D * (u_c**2 + v_c**2)
            ] dA

    and

        E_T =
            1/2 integral [
                gamma**2 * D**2
            ] dA.

    Scalar-centred velocities are obtained only from adjacent bounded
    C-grid faces.

    No additional physical terms are introduced.

    Returns
    -------
    dict
        Keys:

            energy_kinetic
            energy_thermal
            energy_total
    """

    dx, dy = (
        _spacing(
            dx,
            dy,
        )
    )

    if epsilon is None:

        epsilon = p.epsilon

    epsilon = float(
        epsilon
    )

    D = np.asarray(
        D,
        dtype=float,
    )

    gamma = np.asarray(
        gamma,
        dtype=float,
    )

    if D.shape != gamma.shape:

        raise ValueError(
            "D and gamma must have the same scalar-grid shape."
        )

    if (
        np.any(
            D <= 0.0
        )
        or not np.all(
            np.isfinite(
                D
            )
        )
    ):

        raise ValueError(
            "Energy requires positive finite D."
        )

    if not np.all(
        np.isfinite(
            gamma
        )
    ):

        raise ValueError(
            "Energy requires finite gamma."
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
        != D.shape
    ):

        raise ValueError(
            "u is incompatible with the scalar grid."
        )

    if (
        v_center.shape
        != D.shape
    ):

        raise ValueError(
            "v is incompatible with the scalar grid."
        )

    kinetic = (
        0.5
        * epsilon
        * np.sum(
            D
            * (
                u_center**2
                + v_center**2
            )
        )
        * dx
        * dy
    )

    thermal = (
        0.5
        * np.sum(
            gamma**2
            * D**2
        )
        * dx
        * dy
    )

    total = (
        kinetic
        + thermal
    )

    return {
        "energy_kinetic": float(
            kinetic
        ),
        "energy_thermal": float(
            thermal
        ),
        "energy_total": float(
            total
        ),
    }


# =====================================================================
# Saved-time derivative
# =====================================================================


def temporal_derivative(
    q,
    dt,
):
    """
    Differentiate a saved field along its first axis.

    Interior records use the second-order centred formula.

    The first and final records use second-order one-sided formulas.
    """

    q = np.asarray(
        q,
        dtype=float,
    )

    dt = float(
        dt
    )

    if (
        q.ndim < 1
        or q.shape[
            0
        ] < 3
    ):

        raise ValueError(
            "At least three time records are required."
        )

    if (
        dt <= 0.0
        or not np.isfinite(
            dt
        )
    ):

        raise ValueError(
            "dt must be positive and finite."
        )

    dq_dt = np.empty_like(
        q
    )

    dq_dt[
        1:-1
    ] = (
        q[
            2:
        ]
        - q[
            :-2
        ]
    ) / (
        2.0
        * dt
    )

    dq_dt[
        0
    ] = (
        -3.0
        * q[
            0
        ]
        + 4.0
        * q[
            1
        ]
        - q[
            2
        ]
    ) / (
        2.0
        * dt
    )

    dq_dt[
        -1
    ] = (
        3.0
        * q[
            -1
        ]
        - 4.0
        * q[
            -2
        ]
        + q[
            -3
        ]
    ) / (
        2.0
        * dt
    )

    return dq_dt


# =====================================================================
# Material PV tendency
# =====================================================================


def material_pv_tendency(
    q_t,
    q,
    u,
    v,
    dx=None,
    dy=None,
):
    """
    Diagnose

        Dq/Dt =
            q_t
            + u_c * q_x
            + v_c * q_y.

    q has no prescribed physical boundary trace, so its spatial
    derivatives use the generic bounded scalar derivative.
    """

    dx, dy = (
        _spacing(
            dx,
            dy,
        )
    )

    q_t = np.asarray(
        q_t,
        dtype=float,
    )

    q = np.asarray(
        q,
        dtype=float,
    )

    if q_t.shape != q.shape:

        raise ValueError(
            "q_t and q must have the same shape."
        )

    advection = (
        material_advection(
            q,
            u,
            v,
            dx,
            dy,
            trace=None,
        )
    )

    return (
        q_t
        + advection
    )


# =====================================================================
# Frozen signed circulation diagnostics
# =====================================================================


def circulation_components(
    zeta,
    dx=None,
    dy=None,
):
    """Return positive, negative, and net circulation from relative vorticity.

    The frozen experiment definition is

        Gamma_plus  = integral max(zeta, 0) dA,
        Gamma_minus = integral min(zeta, 0) dA,
        Gamma_net   = Gamma_plus + Gamma_minus.

    Gamma_plus is non-negative and Gamma_minus is non-positive.  The
    supplied ``zeta`` must be the existing scalar-centred relative-vorticity
    diagnostic; this routine does not recompute vorticity with a different
    discretization.
    """
    dx, dy = _spacing(dx, dy)
    zeta = np.asarray(zeta, dtype=float)

    if zeta.ndim != 2:
        raise ValueError("zeta must be a two-dimensional scalar-centred field.")
    if not np.all(np.isfinite(zeta)):
        raise FloatingPointError("zeta contains non-finite values.")

    cell_area = dx * dy
    gamma_plus = float(np.sum(np.maximum(zeta, 0.0)) * cell_area)
    gamma_minus = float(np.sum(np.minimum(zeta, 0.0)) * cell_area)
    gamma_net = float(gamma_plus + gamma_minus)

    return {
        "circulation_positive": gamma_plus,
        "circulation_negative": gamma_minus,
        "circulation_net": gamma_net,
    }


# =====================================================================
# Scalar diagnostic metrics
# =====================================================================


def rms(
    field,
):
    """
    Return the NaN-aware root-mean-square value.
    """

    field = np.asarray(
        field,
        dtype=float,
    )

    return float(
        np.sqrt(
            np.nanmean(
                field**2
            )
        )
    )


def scalar_metrics(
    jacobian,
    zeta,
    source,
    tendency=None,
    residual=None,
    dx=None,
    dy=None,
):
    """
    Return scalar diagnostic measures for one saved state.
    """

    dx, dy = (
        _spacing(
            dx,
            dy,
        )
    )

    jacobian = np.asarray(
        jacobian,
        dtype=float,
    )

    zeta = np.asarray(
        zeta,
        dtype=float,
    )

    source = np.asarray(
        source,
        dtype=float,
    )

    circulation = circulation_components(
        zeta,
        dx,
        dy,
    )

    metrics = {
        "signed_jacobian_rms": (
            rms(
                jacobian
            )
        ),
        "vorticity_rms": (
            rms(
                zeta
            )
        ),
        "vorticity_max_abs": (
            float(
                np.nanmax(
                    np.abs(
                        zeta
                    )
                )
            )
        ),
        "enstrophy": (
            float(
                0.5
                * np.nansum(
                    zeta**2
                )
                * dx
                * dy
            )
        ),
        "pv_source_rms": (
            rms(
                source
            )
        ),
        "circulation_positive": circulation["circulation_positive"],
        "circulation_negative": circulation["circulation_negative"],
        "circulation_net": circulation["circulation_net"],
    }

    if tendency is not None:

        metrics[
            "material_pv_tendency_rms"
        ] = (
            rms(
                tendency
            )
        )

    if residual is not None:

        metrics[
            "pv_budget_residual_rms"
        ] = (
            rms(
                residual
            )
        )

    return metrics


# =====================================================================
# Instantaneous diagnostic bundle
# =====================================================================


def instantaneous_diagnostics(
    u,
    v,
    xi,
    gamma,
    dx=None,
    dy=None,
    D_ref=None,
    Fr=None,
    rho_ref=None,
    f0=None,
    epsilon=None,
):
    """
    Diagnose all state-local scalar fields required by the model.

    Returned fields
    ---------------
    D
    theta
    theta_rho
    rho

    D_x
    D_y
    grad_D_magnitude

    theta_x
    theta_y
    grad_theta_magnitude

    misalignment_angle
    signed_jacobian

    relative_vorticity
    total_vorticity
    potential_vorticity
    pv_source

    Notes
    -----
    Energy is intentionally returned by `energy_components()` rather
    than this function because energy is a domain-integrated scalar
    diagnostic rather than a spatial field.
    """

    D = (
        thickness(
            xi,
            D_ref,
            require_positive=True,
        )
    )

    (
        theta,
        theta_rho,
        rho,
    ) = (
        thermodynamic_fields(
            gamma,
            Fr,
            rho_ref,
        )
    )

    gradients = (
        gradient_fields(
            D,
            theta,
            dx,
            dy,
            p.C_theta,
        )
    )

    jacobian = (
        gradients[
            "D_x"
        ]
        * gradients[
            "theta_y"
        ]
        - gradients[
            "D_y"
        ]
        * gradients[
            "theta_x"
        ]
    )

    angle = (
        misalignment_angle(
            D,
            theta,
            dx,
            dy,
            p.C_theta,
        )
    )

    zeta = (
        relative_vorticity(
            u,
            v,
            dx,
            dy,
        )
    )

    omega_a = (
        total_vorticity(
            zeta,
            f0,
            epsilon,
        )
    )

    q = (
        potential_vorticity(
            omega_a,
            D,
        )
    )

    source = (
        pv_source(
            jacobian,
            D,
        )
    )

    diagnostics = {
        "D": D,
        "theta": theta,
        "theta_rho": theta_rho,
        "rho": rho,
        "misalignment_angle": angle,
        "signed_jacobian": jacobian,
        "relative_vorticity": zeta,
        "total_vorticity": omega_a,
        "potential_vorticity": q,
        "pv_source": source,
    }

    diagnostics.update(
        gradients
    )

    return diagnostics


