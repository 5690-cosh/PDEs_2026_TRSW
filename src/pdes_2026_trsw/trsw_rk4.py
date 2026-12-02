"""Semi-discrete TRSW equations and classical RK4 on a bounded Arakawa C-grid."""

import numpy as np

import parameters as p

from solid_wall_operators import (
    scalar_to_u,
    scalar_to_v,
    scalar_normal_gradient_to_u,
    scalar_normal_gradient_to_v,
    u_to_center,
    v_to_center,
    v_to_u,
    u_to_v,
    ddx_u,
    ddy_u,
    ddx_v,
    ddy_v,
    flux_divergence,
    scalar_gradient_with_trace,
    enforce_impermeability,
)


def _validated_stage(
    u,
    v,
    xi,
    gamma,
):
    """Validate and prepare one RK4 stage state.

    The wall-normal velocity condition

        n_hat . u = 0

    is imposed before every RHS evaluation.

    The scalar prognostic variables are not projected at the walls.
    In particular, gamma remains an interior cell-centred prognostic
    field. The fixed geometric boundary trace C_gamma is supplied
    only to boundary-aware operators that require it.
    """

    u, v = enforce_impermeability(
        u,
        v,
        copy=True,
    )

    D = (
        p.D_ref
        + np.asarray(
            xi,
            dtype=np.float64,
        )
    )

    gamma = np.asarray(
        gamma,
        dtype=np.float64,
    )

    if (
        not np.all(
            np.isfinite(D)
        )
        or np.any(
            D <= 0.0
        )
    ):
        raise FloatingPointError(
            "non-positive or non-finite "
            "layer thickness in RK stage"
        )

    if (
        not np.all(
            np.isfinite(gamma)
        )
        or np.any(
            gamma < 0.0
        )
    ):
        raise FloatingPointError(
            "negative or non-finite "
            "gamma in RK stage"
        )

    return (
        u,
        v,
        np.asarray(
            xi,
            dtype=np.float64,
        ),
        gamma,
        D,
    )


def solve(
    u,
    v,
    xi,
    gamma,
):
    """Return the bounded-grid TRSW tendencies.

    Prognostic variables are

        u,
        v,
        xi,
        gamma.

    The governing equations are

        epsilon (
            u_t
            + u u_x
            + v u_y
        )
        - f0 v
        + gamma (D gamma)_x
        = 0,

        epsilon (
            v_t
            + u v_x
            + v v_y
        )
        + f0 u
        + gamma (D gamma)_y
        = 0,

        xi_t
        + div(D u_vec)
        = 0,

        gamma_t
        + u gamma_x
        + v gamma_y
        = 0,

    with

        D = D_ref + xi.

    The physical wall conditions are

        u = 0

    on west/east walls,

        v = 0

    on south/north walls, and

        n_hat x grad(theta) = 0,

    where

        theta = gamma**2.

    The thermal condition is represented through the fixed
    geometric trace C_gamma rather than by overwriting the
    prognostic gamma field.
    """

    (
        u,
        v,
        xi,
        gamma,
        D,
    ) = _validated_stage(
        u,
        v,
        xi,
        gamma,
    )


    # =============================================================
    # Cross-grid velocity interpolation.
    #
    # v_at_u is v interpolated to u locations.
    #
    # u_at_v is u interpolated to v locations.
    #
    # The bounded interpolation operators do not wrap values from
    # one physical wall to the opposite wall.
    # =============================================================

    v_at_u = v_to_u(
        v
    )

    u_at_v = u_to_v(
        u
    )


    # =============================================================
    # Momentum advection.
    #
    # u equation:
    #
    #     u u_x + v u_y
    #
    # v equation:
    #
    #     u v_x + v v_y
    #
    # =============================================================

    adv_u = (
        u
        * ddx_u(
            u,
            p.dx,
        )
        + v_at_u
        * ddy_u(
            u,
            p.dy,
        )
    )

    adv_v = (
        u_at_v
        * ddx_v(
            v,
            p.dx,
        )
        + v
        * ddy_v(
            v,
            p.dy,
        )
    )


    # =============================================================
    # Thermal-pressure force.
    #
    # The native TRSW force is retained:
    #
    #     gamma grad(D gamma).
    #
    # D gamma is scalar-centred.
    #
    # gamma is interpolated to the corresponding velocity faces.
    #
    # At physical walls, the fixed thermal trace C_gamma is supplied
    # to the interpolation operator.
    # =============================================================

    Dgamma = (
        D
        * gamma
    )

    gamma_at_u = scalar_to_u(
        gamma,
        p.C_gamma,
    )

    gamma_at_v = scalar_to_v(
        gamma,
        p.C_gamma,
    )

    Dgamma_x_at_u = (
        scalar_normal_gradient_to_u(
            Dgamma,
            p.dx,
        )
    )

    Dgamma_y_at_v = (
        scalar_normal_gradient_to_v(
            Dgamma,
            p.dy,
        )
    )

    pressure_u = (
        gamma_at_u
        * Dgamma_x_at_u
    )

    pressure_v = (
        gamma_at_v
        * Dgamma_y_at_v
    )


    # =============================================================
    # Momentum tendencies.
    #
    # From
    #
    # epsilon (
    #     u_t + u u_x + v u_y
    # )
    # - f0 v
    # + gamma (D gamma)_x
    # = 0,
    #
    # we obtain
    #
    # u_t =
    #
    #     -(u u_x + v u_y)
    #     + f0 v / epsilon
    #     - gamma (D gamma)_x / epsilon.
    #
    # Similarly,
    #
    # v_t =
    #
    #     -(u v_x + v v_y)
    #     - f0 u / epsilon
    #     - gamma (D gamma)_y / epsilon.
    # =============================================================

    du_dt = (
        -adv_u
        + (
            p.f0
            * v_at_u
            / p.epsilon
        )
        - (
            pressure_u
            / p.epsilon
        )
    )

    dv_dt = (
        -adv_v
        - (
            p.f0
            * u_at_v
            / p.epsilon
        )
        - (
            pressure_v
            / p.epsilon
        )
    )


    # =============================================================
    # Exact impermeability of the velocity tendencies.
    #
    # The wall-normal velocity components are fixed degrees of
    # freedom:
    #
    #     u = 0
    #
    # at west/east walls and
    #
    #     v = 0
    #
    # at south/north walls.
    #
    # Their tendencies must therefore also be exactly zero.
    # =============================================================

    du_dt[0, :] = 0.0
    du_dt[-1, :] = 0.0

    dv_dt[:, 0] = 0.0
    dv_dt[:, -1] = 0.0


    # =============================================================
    # Conservative thickness equation.
    #
    #     D_t + div(D u_vec) = 0.
    #
    # Since
    #
    #     D = D_ref + xi
    #
    # with constant D_ref,
    #
    #     xi_t = -div(D u_vec).
    #
    # D is interpolated to the velocity faces.
    # =============================================================

    D_at_u = scalar_to_u(
        D
    )

    D_at_v = scalar_to_v(
        D
    )

    flux_x = (
        D_at_u
        * u
    )

    flux_y = (
        D_at_v
        * v
    )


    # -------------------------------------------------------------
    # Impermeability implies exactly zero normal thickness flux.
    #
    # These assignments are explicit even though u and v have
    # already been projected to satisfy the wall condition.
    # -------------------------------------------------------------

    flux_x[0, :] = 0.0
    flux_x[-1, :] = 0.0

    flux_y[:, 0] = 0.0
    flux_y[:, -1] = 0.0


    dxi_dt = (
        -flux_divergence(
            flux_x,
            flux_y,
            p.dx,
            p.dy,
        )
    )


    # =============================================================
    # Thermal advection.
    #
    #     gamma_t
    #     + u gamma_x
    #     + v gamma_y
    #     = 0.
    #
    # gamma is cell-centred.
    #
    # The fixed geometric boundary trace C_gamma is supplied to the
    # boundary-aware gradient operator.
    #
    # This permits a nonzero normal thermal gradient while enforcing
    # the connected constant thermal trace.
    # =============================================================

    gamma_x, gamma_y = (
        scalar_gradient_with_trace(
            gamma,
            p.dx,
            p.dy,
            p.C_gamma,
        )
    )

    u_center = u_to_center(
        u
    )

    v_center = v_to_center(
        v
    )

    dgamma_dt = (
        -(
            u_center
            * gamma_x
            + v_center
            * gamma_y
        )
    )


    return (
        du_dt,
        dv_dt,
        dxi_dt,
        dgamma_dt,
    )


def _stage(
    base,
    tendency,
    factor,
):
    """Construct an intermediate RK4 stage state."""

    return tuple(
        q
        + factor * k
        for q, k in zip(
            base,
            tendency,
        )
    )


def rk4(
    ts,
):
    """Advance history record ts to ts+1 with classical RK4.

    Boundary conditions are enforced before every RHS evaluation and
    again on the completed RK4 state.
    """

    # =============================================================
    # Completed state at the beginning of the timestep.
    # =============================================================

    state0 = (
        p.u[:, :, ts].copy(),
        p.v[:, :, ts].copy(),
        p.xi[:, :, ts].copy(),
        p.gamma[:, :, ts].copy(),
    )


    # -------------------------------------------------------------
    # Enforce impermeability before the first RHS evaluation.
    # -------------------------------------------------------------

    u0, v0 = enforce_impermeability(
        state0[0],
        state0[1],
        copy=True,
    )

    state0 = (
        u0,
        v0,
        state0[2],
        state0[3],
    )


    # =============================================================
    # RK4 stage 1.
    # =============================================================

    k1 = solve(
        *state0
    )


    # =============================================================
    # RK4 stage 2.
    #
    # solve() itself enforces the wall conditions on the intermediate
    # velocity state before evaluating the RHS.
    # =============================================================

    state2 = _stage(
        state0,
        k1,
        0.5 * p.dt,
    )

    k2 = solve(
        *state2
    )


    # =============================================================
    # RK4 stage 3.
    # =============================================================

    state3 = _stage(
        state0,
        k2,
        0.5 * p.dt,
    )

    k3 = solve(
        *state3
    )


    # =============================================================
    # RK4 stage 4.
    # =============================================================

    state4 = _stage(
        state0,
        k3,
        p.dt,
    )

    k4 = solve(
        *state4
    )


    # =============================================================
    # Classical RK4 combination.
    #
    # q_(n+1) =
    #
    #     q_n
    #     + dt/6
    #       (
    #           k1
    #           + 2 k2
    #           + 2 k3
    #           + k4
    #       ).
    # =============================================================

    factor = (
        p.dt
        / 6.0
    )

    new = tuple(
        q
        + factor
        * (
            a
            + 2.0 * b
            + 2.0 * c
            + d
        )
        for (
            q,
            a,
            b,
            c,
            d,
        ) in zip(
            state0,
            k1,
            k2,
            k3,
            k4,
        )
    )


    # =============================================================
    # Enforce exact wall-normal velocity on the completed state.
    # =============================================================

    unew, vnew = (
        enforce_impermeability(
            new[0],
            new[1],
            copy=True,
        )
    )

    xinew = new[2]
    gammanew = new[3]


    # =============================================================
    # Completed-state validation.
    # =============================================================

    if (
        not np.all(
            np.isfinite(unew)
        )
        or not np.all(
            np.isfinite(vnew)
        )
    ):
        raise FloatingPointError(
            "non-finite velocity at "
            f"timestep {ts + 1}"
        )


    Dnew = (
        p.D_ref
        + xinew
    )

    if (
        not np.all(
            np.isfinite(Dnew)
        )
        or np.any(
            Dnew <= 0.0
        )
    ):
        raise FloatingPointError(
            "non-positive or non-finite "
            "thickness at "
            f"timestep {ts + 1}"
        )


    if (
        not np.all(
            np.isfinite(gammanew)
        )
        or np.any(
            gammanew < 0.0
        )
    ):
        raise FloatingPointError(
            "negative or non-finite "
            "gamma at "
            f"timestep {ts + 1}"
        )


    # =============================================================
    # Store completed prognostic state.
    # =============================================================

    p.u[:, :, ts + 1] = (
        unew
    )

    p.v[:, :, ts + 1] = (
        vnew
    )

    p.xi[:, :, ts + 1] = (
        xinew
    )

    p.gamma[:, :, ts + 1] = (
        gammanew
    )