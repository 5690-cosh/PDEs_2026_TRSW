"""Pure diagnostics for the bounded solid-wall Arakawa C-grid TRSW model.

Two-dimensional inputs use internal (x, y) ordering.

No function mutates the solver state.

Dynamical buoyancy is

    theta = gamma**2.

The authoritative potential-vorticity definitions are

    total_vorticity = f0 + epsilon * zeta

and

    q = (f0 + epsilon * zeta) / D.

The theoretical TRSW PV source is

    J(D, theta) / (2 D).

All spatial operators are boundary-aware and contain no periodic wrapping.
"""

import numpy as np

import parameters as p

from solid_wall_operators import (
    scalar_gradient,
    scalar_gradient_with_trace,
    u_to_center,
    v_to_center,
    signed_jacobian as _signed_jacobian,
    misalignment_angle as _misalignment_angle,
    relative_vorticity_corner,
    corner_to_center,
    relative_vorticity,
    total_vorticity,
    potential_vorticity,
    pv_source,
    material_advection,
)


def _spacing(
    dx,
    dy,
):
    """Return diagnostic grid spacings."""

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


def thermodynamic_fields(
    gamma,
    Fr=None,
    rho_ref=None,
):
    """Return theta, theta_rho and physical density.

    The model buoyancy variable is

        theta = gamma**2.

    The physical relative density contrast is

        theta_rho = Fr**2 * theta.

    Therefore

        rho = rho_ref * (1 - theta_rho).
    """

    gamma = np.asarray(
        gamma,
        dtype=np.float64,
    )

    Fr = float(
        p.Fr
        if Fr is None
        else Fr
    )

    rho_ref = float(
        p.rho_ref
        if rho_ref is None
        else rho_ref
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


def thickness(
    xi,
    D_ref=None,
    require_positive=True,
):
    """Return total layer thickness.

    For the flat-bottom baseline,

        D = D_ref + xi.
    """

    D = (
        float(
            p.D_ref
            if D_ref is None
            else D_ref
        )
        + np.asarray(
            xi,
            dtype=np.float64,
        )
    )

    if not np.all(
        np.isfinite(D)
    ):
        raise ValueError(
            "D contains non-finite values"
        )

    if (
        require_positive
        and np.any(
            D <= 0.0
        )
    ):
        raise ValueError(
            "D must be positive everywhere"
        )

    return D


def signed_jacobian(
    D,
    theta,
    dx=None,
    dy=None,
    theta_trace=None,
):
    """Return the signed thickness-buoyancy Jacobian.

    The authoritative definition is

        J(D, theta)
        =
        D_x theta_y
        -
        D_y theta_x.

    D uses the generic bounded scalar-gradient operator.

    theta uses the fixed geometric thermal boundary trace.
    """

    dx, dy = _spacing(
        dx,
        dy,
    )

    if theta_trace is None:
        theta_trace = p.C_theta

    return _signed_jacobian(
        D,
        theta,
        dx,
        dy,
        theta_trace,
    )


def misalignment_angle(
    D,
    theta,
    dx=None,
    dy=None,
    theta_trace=None,
    relative_tolerance=None,
    absolute_tolerance=None,
):
    """Return the angle between grad(D) and grad(theta).

    The angle lies in

        [0, pi].

    NaN is returned where either gradient direction is numerically
    undefined.

    The thermal gradient uses the fixed connected boundary trace.
    """

    dx, dy = _spacing(
        dx,
        dy,
    )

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


def temporal_derivative(
    q,
    dt,
):
    """Second-order temporal derivative of a uniformly spaced history.

    q must have ordering

        (time, x, y).

    Interior records use centered differences.

    The first and last records use second-order one-sided formulas.
    """

    q = np.asarray(
        q,
        dtype=np.float64,
    )

    if (
        q.ndim < 1
        or q.shape[0] < 3
    ):
        raise ValueError(
            "at least three time records "
            "are required"
        )

    dt = float(
        dt
    )

    if dt <= 0.0:
        raise ValueError(
            "dt must be positive"
        )

    out = np.empty_like(
        q
    )

    # Interior records.
    out[1:-1] = (
        q[2:]
        - q[:-2]
    ) / (
        2.0 * dt
    )

    # Initial record.
    out[0] = (
        -3.0 * q[0]
        + 4.0 * q[1]
        - q[2]
    ) / (
        2.0 * dt
    )

    # Final record.
    out[-1] = (
        3.0 * q[-1]
        - 4.0 * q[-2]
        + q[-3]
    ) / (
        2.0 * dt
    )

    return out


def material_pv_tendency(
    q_t,
    q,
    u,
    v,
    dx=None,
    dy=None,
):
    """Return the diagnosed material PV tendency.

    Computes

        q_t
        + u_c q_x
        + v_c q_y

    at scalar centres.

    q gradients use bounded, non-periodic spatial operators.
    """

    dx, dy = _spacing(
        dx,
        dy,
    )

    return (
        np.asarray(
            q_t,
            dtype=np.float64,
        )
        + material_advection(
            q,
            u,
            v,
            dx,
            dy,
        )
    )


def rms(
    a,
):
    """NaN-aware root-mean-square value."""

    a = np.asarray(
        a,
        dtype=np.float64,
    )

    return float(
        np.sqrt(
            np.nanmean(
                a * a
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
    """Return scalar diagnostic measures for one model state."""

    dx, dy = _spacing(
        dx,
        dy,
    )

    result = {
        "signed_jacobian_rms":
            rms(
                jacobian
            ),

        "vorticity_rms":
            rms(
                zeta
            ),

        "vorticity_max_abs":
            float(
                np.nanmax(
                    np.abs(
                        zeta
                    )
                )
            ),

        "enstrophy":
            float(
                0.5
                * np.nansum(
                    np.asarray(
                        zeta,
                        dtype=np.float64,
                    ) ** 2
                )
                * dx
                * dy
            ),

        "pv_source_rms":
            rms(
                source
            ),
    }

    if tendency is not None:

        result[
            "material_pv_tendency_rms"
        ] = rms(
            tendency
        )

    if residual is not None:

        result[
            "pv_budget_residual_rms"
        ] = rms(
            residual
        )

    return result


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
    """Return all state-local diagnostics for one completed state.

    Parameters
    ----------
    u : ndarray
        x velocity on bounded vertical C-grid faces,
        shape (nx+1, ny).

    v : ndarray
        y velocity on bounded horizontal C-grid faces,
        shape (nx, ny+1).

    xi : ndarray
        Free-surface displacement at scalar centres,
        shape (nx, ny).

    gamma : ndarray
        Prognostic thermal variable at scalar centres,
        shape (nx, ny).

    Returns
    -------
    dict
        Scalar-centred diagnostic fields.
    """

    dx, dy = _spacing(
        dx,
        dy,
    )


    # =============================================================
    # Total layer thickness.
    # =============================================================

    D = thickness(
        xi,
        D_ref,
        require_positive=True,
    )


    # =============================================================
    # Thermodynamic fields.
    # =============================================================

    (
        theta,
        theta_rho,
        rho,
    ) = thermodynamic_fields(
        gamma,
        Fr,
        rho_ref,
    )


    # =============================================================
    # Thickness-buoyancy interaction.
    #
    # The theta gradient uses the fixed connected boundary trace
    #
    #     theta | boundary = C_theta.
    #
    # This preserves the intended condition
    #
    #     n_hat x grad(theta) = 0
    #
    # while allowing a nonzero normal theta gradient.
    # =============================================================

    J = signed_jacobian(
        D,
        theta,
        dx,
        dy,
        p.C_theta,
    )


    # =============================================================
    # Gradient misalignment.
    # =============================================================

    angle = misalignment_angle(
        D,
        theta,
        dx,
        dy,
        p.C_theta,
    )


    # =============================================================
    # Relative vorticity.
    #
    # Native C-grid curl:
    #
    #     zeta = v_x - u_y
    #
    # is first evaluated at geometric corners and then averaged to
    # scalar centres.
    # =============================================================

    zeta = relative_vorticity(
        u,
        v,
        dx,
        dy,
    )


    # =============================================================
    # Total nondimensional vorticity.
    #
    # IMPORTANT:
    #
    #     total = f0 + epsilon * zeta
    #
    # not
    #
    #     f0 + zeta.
    # =============================================================

    total = total_vorticity(
        zeta,
        p.f0
        if f0 is None
        else f0,
        p.epsilon
        if epsilon is None
        else epsilon,
    )


    # =============================================================
    # Potential vorticity.
    #
    #     q =
    #         (
    #             f0
    #             + epsilon zeta
    #         )
    #         / D.
    # =============================================================

    q = potential_vorticity(
        total,
        D,
    )


    # =============================================================
    # Theoretical PV source.
    #
    #     S_q =
    #         J(D, theta)
    #         / (2 D).
    #
    # No additional Fr^-2 or epsilon^-1 factor is introduced.
    # =============================================================

    source = pv_source(
        J,
        D,
    )


    return {
        "D":
            D,

        "theta":
            theta,

        "theta_rho":
            theta_rho,

        "rho":
            rho,

        "misalignment_angle":
            angle,

        "signed_jacobian":
            J,

        "relative_vorticity":
            zeta,

        "total_vorticity":
            total,

        "potential_vorticity":
            q,

        "pv_source":
            source,
    }