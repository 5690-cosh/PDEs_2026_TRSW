"""
Diagnostics for the bounded solid-wall TRSW model.

The authoritative diagnostic definitions are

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

The thickness gradient uses the generic bounded scalar derivative.

The theta gradient uses the fixed connected geometric thermal trace.

Relative vorticity is first evaluated at native geometric C-grid corners
and then reconstructed to scalar centres.

No periodic wrapping is used.
"""

import numpy as np

import parameters as p

from solid_wall_operators import (
    signed_jacobian as _signed_jacobian,
    misalignment_angle as _misalignment_angle,
    relative_vorticity,
    total_vorticity,
    potential_vorticity,
    pv_source,
    material_advection,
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

    Parameters
    ----------
    gamma
        Prognostic square-root model-buoyancy field.

    Fr
        Froude number. If omitted, parameters.Fr is used.

    rho_ref
        Reference density. If omitted, parameters.rho_ref is used.

    Returns
    -------
    theta, theta_rho, rho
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

    if not np.isfinite(
        Fr
    ):
        raise ValueError(
            "Fr must be finite."
        )

    if Fr <= 0.0:
        raise ValueError(
            "Fr must be positive."
        )

    if not np.isfinite(
        rho_ref
    ):
        raise ValueError(
            "rho_ref must be finite."
        )

    if rho_ref <= 0.0:
        raise ValueError(
            "rho_ref must be positive."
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

    xi = np.asarray(
        xi,
        dtype=float,
    )

    if D_ref is None:
        D_ref = p.D_ref

    D_ref = float(
        D_ref
    )

    if not np.isfinite(
        D_ref
    ):
        raise ValueError(
            "D_ref must be finite."
        )

    D = (
        D_ref
        + xi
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
            "D must be strictly positive."
        )

    return D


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
    Diagnose the signed thickness-buoyancy Jacobian.

    J(D, theta) =
        D_x * theta_y
        - D_y * theta_x

    D uses the generic bounded scalar derivative.

    theta uses the fixed connected geometric thermal trace.
    """

    if dx is None:
        dx = p.dx

    if dy is None:
        dy = p.dy

    if theta_trace is None:
        theta_trace = p.C_theta

    return _signed_jacobian(
        D,
        theta,
        dx,
        dy,
        theta_trace,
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

    The angle lies in

        0 <= alpha <= pi.

    Where either gradient magnitude is below the scale-aware tolerance,
    NaN is returned.
    """

    if dx is None:
        dx = p.dx

    if dy is None:
        dy = p.dy

    if theta_trace is None:
        theta_trace = p.C_theta

    if relative_tolerance is None:
        relative_tolerance = (
            p.diagnostic_gradient_relative_tolerance
        )

    if absolute_tolerance is None:
        absolute_tolerance = (
            p.diagnostic_gradient_absolute_tolerance
        )

    return _misalignment_angle(
        D,
        theta,
        dx,
        dy,
        theta_trace,
        relative_tolerance,
        absolute_tolerance,
    )


# =====================================================================
# Saved-time derivative
# =====================================================================


def temporal_derivative(
    q,
    dt,
):
    """
    Differentiate a saved field along its first axis.

    The first axis is interpreted as time.

    Interior records use the second-order centred formula.

    The first record uses the second-order forward formula.

    The final record uses the second-order backward formula.

    Parameters
    ----------
    q
        Array with shape

            (time, ...)

    dt
        Uniform saved-output interval.

    Returns
    -------
    dq_dt
        Array with the same shape as q.
    """

    q = np.asarray(
        q,
        dtype=float,
    )

    dt = float(
        dt
    )

    if q.ndim < 1:
        raise ValueError(
            "q must contain a time axis."
        )

    if q.shape[0] < 3:
        raise ValueError(
            "At least three saved records are required."
        )

    if not np.isfinite(
        dt
    ):
        raise ValueError(
            "dt must be finite."
        )

    if dt <= 0.0:
        raise ValueError(
            "dt must be positive."
        )

    dq_dt = np.empty_like(
        q
    )


    # -----------------------------------------------------------------
    # Interior saved times.
    # -----------------------------------------------------------------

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


    # -----------------------------------------------------------------
    # First saved time.
    # -----------------------------------------------------------------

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


    # -----------------------------------------------------------------
    # Final saved time.
    # -----------------------------------------------------------------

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
# Diagnosed material PV tendency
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

    q is not assigned a physical boundary trace in the model.

    Therefore its spatial derivatives use the generic bounded scalar
    derivative rather than the thermal fixed-trace derivative.
    """

    if dx is None:
        dx = p.dx

    if dy is None:
        dy = p.dy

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
# Scalar diagnostic metrics
# =====================================================================


def rms(
    field,
):
    """Return the NaN-aware root-mean-square value."""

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

    Returned keys
    -------------
    signed_jacobian_rms

    vorticity_rms

    vorticity_max_abs

    enstrophy

    pv_source_rms

    material_pv_tendency_rms
        Included when `tendency` is supplied.

    pv_budget_residual_rms
        Included when `residual` is supplied.
    """

    if dx is None:
        dx = p.dx

    if dy is None:
        dy = p.dy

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
    Diagnose all instantaneous spatial fields required by the model.

    Parameters
    ----------
    u
        Bounded u-face velocity with shape (nx + 1, ny).

    v
        Bounded v-face velocity with shape (nx, ny + 1).

    xi
        Scalar-centred free-surface displacement.

    gamma
        Scalar-centred prognostic thermal field.

    Returns
    -------
    diagnostics
        Dictionary containing

            D
            theta
            theta_rho
            rho
            misalignment_angle
            signed_jacobian
            relative_vorticity
            total_vorticity
            potential_vorticity
            pv_source
    """

    if dx is None:
        dx = p.dx

    if dy is None:
        dy = p.dy

    if D_ref is None:
        D_ref = p.D_ref

    if Fr is None:
        Fr = p.Fr

    if rho_ref is None:
        rho_ref = p.rho_ref

    if f0 is None:
        f0 = p.f0

    if epsilon is None:
        epsilon = p.epsilon


    # -----------------------------------------------------------------
    # Thickness.
    # -----------------------------------------------------------------

    D = (
        thickness(
            xi,
            D_ref=D_ref,
            require_positive=True,
        )
    )


    # -----------------------------------------------------------------
    # Thermodynamic fields.
    # -----------------------------------------------------------------

    (
        theta,
        theta_rho,
        rho,
    ) = (
        thermodynamic_fields(
            gamma,
            Fr=Fr,
            rho_ref=rho_ref,
        )
    )


    # -----------------------------------------------------------------
    # Thickness-buoyancy geometry.
    # -----------------------------------------------------------------

    jacobian = (
        _signed_jacobian(
            D,
            theta,
            dx,
            dy,
            p.C_theta,
        )
    )

    angle = (
        _misalignment_angle(
            D,
            theta,
            dx,
            dy,
            p.C_theta,
            p.diagnostic_gradient_relative_tolerance,
            p.diagnostic_gradient_absolute_tolerance,
        )
    )


    # -----------------------------------------------------------------
    # Relative vorticity.
    #
    # Native curl is evaluated at geometric corners and reconstructed
    # to scalar centres by the bounded operator.
    # -----------------------------------------------------------------

    zeta = (
        relative_vorticity(
            u,
            v,
            dx,
            dy,
        )
    )


    # -----------------------------------------------------------------
    # Total nondimensional vorticity.
    # -----------------------------------------------------------------

    omega_a = (
        total_vorticity(
            zeta,
            f0,
            epsilon,
        )
    )


    # -----------------------------------------------------------------
    # Potential vorticity.
    # -----------------------------------------------------------------

    q = (
        potential_vorticity(
            omega_a,
            D,
        )
    )


    # -----------------------------------------------------------------
    # Theoretical TRSW PV source.
    # -----------------------------------------------------------------

    source = (
        pv_source(
            jacobian,
            D,
        )
    )

    return {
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


