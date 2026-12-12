"""
Bounded TRSW right-hand side and classical RK4 time integration.

The prognostic variables are

    u, v, xi, gamma

with

    D = D_ref + xi

and

    theta = gamma**2.

The physical momentum equations are

    epsilon * (
        u_t
        + u * u_x
        + v * u_y
    )
    - f0 * v
    + gamma * (D * gamma)_x
    = 0

and

    epsilon * (
        v_t
        + u * v_x
        + v * v_y
    )
    + f0 * u
    + gamma * (D * gamma)_y
    = 0.

The thickness equation is

    xi_t
    + (D * u)_x
    + (D * v)_y
    = 0.

The thermal equation is

    gamma_t
    + u * gamma_x
    + v * gamma_y
    = 0.

Solid-wall implementation
-------------------------
West/east wall-normal u values and tendencies are exactly zero.

South/north wall-normal v values and tendencies are exactly zero.

Tangential velocity remains dynamically active.

The wall-normal momentum degrees of freedom are constrained rather than
evolved. Therefore numerical zeros stored at those locations must not be
interpreted as physical zero-normal pressure or buoyancy gradients.

The fixed connected thermal trace is used only by wall-aware scalar
thermal derivatives. Cell-centred gamma is never projected or
overwritten to enforce the thermal boundary condition.

No periodic wrapping is used.
"""

import numpy as np

import parameters as p

from solid_wall_operators import (
    enforce_impermeability,
    v_to_u,
    u_to_v,
    ddx_u,
    ddy_u,
    ddx_v,
    ddy_v,
    scalar_to_u,
    scalar_to_v,
    scalar_normal_gradient_to_u,
    scalar_normal_gradient_to_v,
    flux_divergence,
    scalar_gradient_with_trace,
    u_to_center,
    v_to_center,
)


# =====================================================================
# Stage-state validation
# =====================================================================


def _prepare_state(
    u,
    v,
    xi,
    gamma,
):
    """
    Prepare and validate one RK stage state.

    The wall-normal velocity constraints are imposed before every RHS
    evaluation.

    The scalar prognostic fields xi and gamma are not projected or
    modified.

    Returns
    -------
    u_stage, v_stage, xi_stage, gamma_stage, D
    """

    u_stage, v_stage = (
        enforce_impermeability(
            u,
            v,
            copy=True,
        )
    )

    xi_stage = np.asarray(
        xi,
        dtype=float,
    )

    gamma_stage = np.asarray(
        gamma,
        dtype=float,
    )

    D = (
        p.D_ref
        + xi_stage
    )


    # -----------------------------------------------------------------
    # Shape checks.
    # -----------------------------------------------------------------

    if u_stage.shape != (
        p.nx + 1,
        p.ny,
    ):
        raise ValueError(
            "u has an incompatible bounded C-grid shape."
        )

    if v_stage.shape != (
        p.nx,
        p.ny + 1,
    ):
        raise ValueError(
            "v has an incompatible bounded C-grid shape."
        )

    if xi_stage.shape != (
        p.nx,
        p.ny,
    ):
        raise ValueError(
            "xi has an incompatible scalar-grid shape."
        )

    if gamma_stage.shape != (
        p.nx,
        p.ny,
    ):
        raise ValueError(
            "gamma has an incompatible scalar-grid shape."
        )


    # -----------------------------------------------------------------
    # Finiteness.
    # -----------------------------------------------------------------

    for name, field in (
        (
            "u",
            u_stage,
        ),
        (
            "v",
            v_stage,
        ),
        (
            "xi",
            xi_stage,
        ),
        (
            "gamma",
            gamma_stage,
        ),
        (
            "D",
            D,
        ),
    ):

        if not np.all(
            np.isfinite(
                field
            )
        ):
            raise FloatingPointError(
                f"Non-finite values detected in RK stage {name}."
            )


    # -----------------------------------------------------------------
    # Physical admissibility.
    # -----------------------------------------------------------------

    #if np.any(
    #    D <= 0.0
    #):
    #    raise FloatingPointError(
    #        "Non-positive total thickness detected in RK stage."
    #    )

    if np.any(D <= 0.0):

        i, j = np.unravel_index(
            np.argmin(D),
            D.shape,
        )

        raise FloatingPointError(
            "\nNon-positive total thickness detected.\n"
            f"Minimum D: {D[i, j]:.10e}\n"
            f"Maximum D: {np.max(D):.10e}\n"
            f"Minimum xi: {np.min(xi_stage):.10e}\n"
            f"Location: ({i}, {j})\n"
            f"Number of invalid cells: {np.count_nonzero(D <= 0.0)}"
        )

    if np.any(
        gamma_stage < 0.0
    ):
        raise FloatingPointError(
            "Negative gamma detected in RK stage."
        )


    # -----------------------------------------------------------------
    # Exact impermeability.
    # -----------------------------------------------------------------

    if not np.array_equal(
        u_stage[
            0,
            :,
        ],
        np.zeros(
            p.ny,
            dtype=float,
        ),
    ):
        raise FloatingPointError(
            "West-wall u is not exactly zero."
        )

    if not np.array_equal(
        u_stage[
            -1,
            :,
        ],
        np.zeros(
            p.ny,
            dtype=float,
        ),
    ):
        raise FloatingPointError(
            "East-wall u is not exactly zero."
        )

    if not np.array_equal(
        v_stage[
            :,
            0,
        ],
        np.zeros(
            p.nx,
            dtype=float,
        ),
    ):
        raise FloatingPointError(
            "South-wall v is not exactly zero."
        )

    if not np.array_equal(
        v_stage[
            :,
            -1,
        ],
        np.zeros(
            p.nx,
            dtype=float,
        ),
    ):
        raise FloatingPointError(
            "North-wall v is not exactly zero."
        )

    return (
        u_stage,
        v_stage,
        xi_stage,
        gamma_stage,
        D,
    )


# =====================================================================
# Momentum advection
# =====================================================================


def _momentum_advection(
    u,
    v,
):
    """
    Evaluate the bounded nonlinear momentum-advection terms.

    Returns
    -------
    adv_u
        u * u_x + v_at_u * u_y

    adv_v
        u_at_v * v_x + v * v_y

    The wall-normal momentum locations remain constrained and their
    values are not dynamically used.
    """

    v_at_u = (
        v_to_u(
            v
        )
    )

    u_at_v = (
        u_to_v(
            u
        )
    )


    # -----------------------------------------------------------------
    # Velocity derivatives at native momentum locations.
    # -----------------------------------------------------------------

    u_x = (
        ddx_u(
            u,
            p.dx,
        )
    )

    u_y = (
        ddy_u(
            u,
            p.dy,
        )
    )

    v_x = (
        ddx_v(
            v,
            p.dx,
        )
    )

    v_y = (
        ddy_v(
            v,
            p.dy,
        )
    )


    # -----------------------------------------------------------------
    # Nonlinear advection.
    # -----------------------------------------------------------------

    adv_u = (
        u
        * u_x
        + v_at_u
        * u_y
    )

    adv_v = (
        u_at_v
        * v_x
        + v
        * v_y
    )


    # -----------------------------------------------------------------
    # Constrained wall-normal momentum entries are unused.
    # -----------------------------------------------------------------

    adv_u[
        0,
        :,
    ] = 0.0

    adv_u[
        -1,
        :,
    ] = 0.0

    adv_v[
        :,
        0,
    ] = 0.0

    adv_v[
        :,
        -1,
    ] = 0.0

    return (
        adv_u,
        adv_v,
        v_at_u,
        u_at_v,
    )


# =====================================================================
# Thermal-pressure force
# =====================================================================


def _thermal_pressure_force(
    D,
    gamma,
):
    """
    Evaluate

        gamma * grad(D * gamma)

    at dynamically active momentum faces.

    At active u faces,

        gamma_u =
            0.5 * (
                gamma[i - 1, j]
                + gamma[i, j]
            )

    and

        (D gamma)_x =
            (
                (D gamma)[i, j]
                - (D gamma)[i - 1, j]
            ) / dx.

    The analogous construction is used at active v faces.

    The wall-normal momentum entries are constrained and therefore
    stored as unused zeros.

    These zeros do NOT imply a physical zero-normal thermal-pressure
    gradient at the wall.
    """

    D_gamma = (
        D
        * gamma
    )


    # -----------------------------------------------------------------
    # Arithmetic gamma interpolation to momentum faces.
    #
    # The outer values returned by scalar_to_u/scalar_to_v are unused
    # because the corresponding wall-normal momentum equations are
    # constrained.
    # -----------------------------------------------------------------

    gamma_u = (
        scalar_to_u(
            gamma
        )
    )

    gamma_v = (
        scalar_to_v(
            gamma
        )
    )


    # -----------------------------------------------------------------
    # Normal gradient of D * gamma at active momentum faces.
    # -----------------------------------------------------------------

    D_gamma_x_u = (
        scalar_normal_gradient_to_u(
            D_gamma,
            p.dx,
        )
    )

    D_gamma_y_v = (
        scalar_normal_gradient_to_v(
            D_gamma,
            p.dy,
        )
    )


    # -----------------------------------------------------------------
    # Thermal-pressure force.
    # -----------------------------------------------------------------

    pressure_u = (
        gamma_u
        * D_gamma_x_u
    )

    pressure_v = (
        gamma_v
        * D_gamma_y_v
    )


    # -----------------------------------------------------------------
    # Explicitly retain unused constrained entries as zero.
    # -----------------------------------------------------------------

    pressure_u[
        0,
        :,
    ] = 0.0

    pressure_u[
        -1,
        :,
    ] = 0.0

    pressure_v[
        :,
        0,
    ] = 0.0

    pressure_v[
        :,
        -1,
    ] = 0.0

    return (
        pressure_u,
        pressure_v,
    )


# =====================================================================
# Conservative thickness tendency
# =====================================================================


def _thickness_tendency(
    D,
    u,
    v,
):
    """
    Evaluate the conservative thickness tendency.

    Face thicknesses are arithmetic averages.

    Each interior face flux is constructed once and shared by the two
    adjacent scalar cells.

    Wall-normal mass flux is exactly zero because the wall-normal
    velocity is exactly zero.
    """

    D_u = (
        scalar_to_u(
            D
        )
    )

    D_v = (
        scalar_to_v(
            D
        )
    )


    # -----------------------------------------------------------------
    # Shared face fluxes.
    # -----------------------------------------------------------------

    flux_x = (
        D_u
        * u
    )

    flux_y = (
        D_v
        * v
    )


    # -----------------------------------------------------------------
    # Exact zero physical wall flux.
    # -----------------------------------------------------------------

    flux_x[
        0,
        :,
    ] = 0.0

    flux_x[
        -1,
        :,
    ] = 0.0

    flux_y[
        :,
        0,
    ] = 0.0

    flux_y[
        :,
        -1,
    ] = 0.0


    # -----------------------------------------------------------------
    # Conservative divergence.
    # -----------------------------------------------------------------

    divergence = (
        flux_divergence(
            flux_x,
            flux_y,
            p.dx,
            p.dy,
        )
    )

    return (
        -divergence
    )


# =====================================================================
# Thermal tendency
# =====================================================================


def _thermal_tendency(
    gamma,
    u,
    v,
):
    """
    Evaluate

        gamma_t
        =
        -u * gamma_x
        -v * gamma_y

    at scalar centres.

    The fixed connected geometric trace C_gamma is used only by the
    wall-aware gamma-gradient operator.

    The cell-centred gamma field itself is not projected or overwritten.
    """

    gamma_x, gamma_y = (
        scalar_gradient_with_trace(
            gamma,
            p.dx,
            p.dy,
            p.C_gamma,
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

    return (
        -(
            u_center
            * gamma_x
            + v_center
            * gamma_y
        )
    )


# =====================================================================
# Full TRSW right-hand side
# =====================================================================


def solve(
    u,
    v,
    xi,
    gamma,
):
    """
    Evaluate the bounded solid-wall TRSW right-hand side.

    Parameters
    ----------
    u
        Shape (nx + 1, ny).

    v
        Shape (nx, ny + 1).

    xi
        Shape (nx, ny).

    gamma
        Shape (nx, ny).

    Returns
    -------
    du_dt, dv_dt, dxi_dt, dgamma_dt

    Notes
    -----
    The input gamma array is never modified.

    Wall-normal velocity values are constrained before evaluating the
    RHS.

    Wall-normal velocity tendencies are exactly zero.
    """

    (
        u_stage,
        v_stage,
        xi_stage,
        gamma_stage,
        D,
    ) = (
        _prepare_state(
            u,
            v,
            xi,
            gamma,
        )
    )


    # -----------------------------------------------------------------
    # Nonlinear momentum advection and cross velocities.
    # -----------------------------------------------------------------

    (
        adv_u,
        adv_v,
        v_at_u,
        u_at_v,
    ) = (
        _momentum_advection(
            u_stage,
            v_stage,
        )
    )


    # -----------------------------------------------------------------
    # Thermal-pressure force.
    # -----------------------------------------------------------------

    (
        pressure_u,
        pressure_v,
    ) = (
        _thermal_pressure_force(
            D,
            gamma_stage,
        )
    )


    # -----------------------------------------------------------------
    # Momentum equations.
    #
    # epsilon * (
    #     u_t + adv_u
    # )
    # - f0 * v_at_u
    # + pressure_u
    # = 0
    #
    # therefore
    #
    # u_t =
    #     -adv_u
    #     + f0 / epsilon * v_at_u
    #     - pressure_u / epsilon
    #
    #
    # epsilon * (
    #     v_t + adv_v
    # )
    # + f0 * u_at_v
    # + pressure_v
    # = 0
    #
    # therefore
    #
    # v_t =
    #     -adv_v
    #     - f0 / epsilon * u_at_v
    #     - pressure_v / epsilon
    # -----------------------------------------------------------------

    du_dt = (
        -adv_u
        + (
            p.f0
            / p.epsilon
        )
        * v_at_u
        - pressure_u
        / p.epsilon
    )

    dv_dt = (
        -adv_v
        - (
            p.f0
            / p.epsilon
        )
        * u_at_v
        - pressure_v
        / p.epsilon
    )


    # -----------------------------------------------------------------
    # Exact constrained wall-normal tendencies.
    #
    # These zeros represent constrained momentum degrees of freedom.
    # They do not represent physical zero-normal force conditions.
    # -----------------------------------------------------------------

    du_dt[
        0,
        :,
    ] = 0.0

    du_dt[
        -1,
        :,
    ] = 0.0

    dv_dt[
        :,
        0,
    ] = 0.0

    dv_dt[
        :,
        -1,
    ] = 0.0


    # -----------------------------------------------------------------
    # Conservative thickness tendency.
    # -----------------------------------------------------------------

    dxi_dt = (
        _thickness_tendency(
            D,
            u_stage,
            v_stage,
        )
    )


    # -----------------------------------------------------------------
    # Material gamma tendency.
    # -----------------------------------------------------------------

    dgamma_dt = (
        _thermal_tendency(
            gamma_stage,
            u_stage,
            v_stage,
        )
    )


    # -----------------------------------------------------------------
    # RHS finiteness.
    # -----------------------------------------------------------------

    for name, tendency in (
        (
            "du_dt",
            du_dt,
        ),
        (
            "dv_dt",
            dv_dt,
        ),
        (
            "dxi_dt",
            dxi_dt,
        ),
        (
            "dgamma_dt",
            dgamma_dt,
        ),
    ):

        if not np.all(
            np.isfinite(
                tendency
            )
        ):
            raise FloatingPointError(
                f"Non-finite values detected in {name}."
            )

    return (
        du_dt,
        dv_dt,
        dxi_dt,
        dgamma_dt,
    )


# =====================================================================
# RK4 helpers
# =====================================================================


def _state_plus_tendency(
    state,
    tendency,
    factor,
):
    """
    Return

        state + factor * tendency

    component by component.
    """

    return tuple(
        field
        + factor
        * derivative

        for (
            field,
            derivative,
        )

        in zip(
            state,
            tendency,
        )
    )


def _enforce_state_impermeability(
    state,
):
    """
    Return an RK state with exact wall-normal velocity constraints.

    xi and gamma are returned unchanged.
    """

    (
        u,
        v,
        xi,
        gamma,
    ) = state

    u_constrained, v_constrained = (
        enforce_impermeability(
            u,
            v,
            copy=True,
        )
    )

    return (
        u_constrained,
        v_constrained,
        xi,
        gamma,
    )


# =====================================================================
# Classical RK4
# =====================================================================


def rk4(u, v, xi, gamma, dt=None, step=None):
    """Advance one explicit state by one classical four-stage RK4 step.

    This routine does not read or write retained histories. The driver owns
    the 4000-step loop and copies only selected states into the 401-record
    histories required by the frozen experiment design.
    """
    if dt is None:
        dt = p.dt
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and strictly positive.")
    if step is not None and (
        not isinstance(step, (int, np.integer)) or step < 0
    ):
        raise ValueError("step must be a non-negative integer or None.")
    label = "unknown" if step is None else str(int(step) + 1)

    state_0 = _enforce_state_impermeability((
        np.asarray(u, dtype=float).copy(),
        np.asarray(v, dtype=float).copy(),
        np.asarray(xi, dtype=float).copy(),
        np.asarray(gamma, dtype=float).copy(),
    ))
    k1 = solve(*state_0)
    state_2 = _enforce_state_impermeability(
        _state_plus_tendency(state_0, k1, 0.5 * dt)
    )
    k2 = solve(*state_2)
    state_3 = _enforce_state_impermeability(
        _state_plus_tendency(state_0, k2, 0.5 * dt)
    )
    k3 = solve(*state_3)
    state_4 = _enforce_state_impermeability(
        _state_plus_tendency(state_0, k3, dt)
    )


    D4 = p.D_ref + state_4[2]

    if np.min(D4) <= 0.0:
        raise FloatingPointError(
            f"RK4 stage 4 failed at step={step}, "
            f"time={step * dt:.8f}, "
            f"D4_min={np.min(D4):.10e}, "
            f"D4_max={np.max(D4):.10e}"
        )

    D_current = p.D_ref + xi
    D_stage4 = p.D_ref + state_4[2]

    print(
        f"step={step}, "
        f"D_current_min={D_current.min():.6e}, "
        f"D_stage4_min={D_stage4.min():.6e}, "
        f"max_u={np.max(np.abs(u)):.6e}, "
        f"max_v={np.max(np.abs(v)):.6e}"
    )

    k4 = solve(*state_4)

    next_state = tuple(
        y0 + (dt / 6.0) * (a + 2.0*b + 2.0*c + d)
        for y0, a, b, c, d in zip(state_0, k1, k2, k3, k4)
    )
    u_next, v_next, xi_next, gamma_next = (
        _enforce_state_impermeability(next_state)
    )
    D_next = p.D_ref + xi_next
    for name, field in (("u", u_next), ("v", v_next), ("xi", xi_next),
                        ("gamma", gamma_next), ("D", D_next)):
        if not np.all(np.isfinite(field)):
            raise FloatingPointError(
                f"Non-finite values after RK4 step {label} in {name}."
            )
    if np.any(D_next <= 0.0):
        raise FloatingPointError(
            f"Non-positive total thickness after RK4 step {label}."
        )
    if np.any(gamma_next < 0.0):
        raise FloatingPointError(f"Negative gamma after RK4 step {label}.")
    if not (np.all(u_next[0, :] == 0.0) and
            np.all(u_next[-1, :] == 0.0)):
        raise FloatingPointError("Wall-normal u is not zero after RK4.")
    if not (np.all(v_next[:, 0] == 0.0) and
            np.all(v_next[:, -1] == 0.0)):
        raise FloatingPointError("Wall-normal v is not zero after RK4.")
    return u_next, v_next, xi_next, gamma_next
