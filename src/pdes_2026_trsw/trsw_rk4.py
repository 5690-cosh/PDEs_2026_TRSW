import numpy as np
import parameters as p


# ============================================================================
# Periodic shift helpers
# ============================================================================

def xp(a):
    return np.roll(a, -1, axis=0)


def xm(a):
    return np.roll(a, 1, axis=0)


def yp(a):
    return np.roll(a, -1, axis=1)


def ym(a):
    return np.roll(a, 1, axis=1)


# ============================================================================
# C-grid interpolation operators
# ============================================================================

def scalar_to_u(a):
    """
    Cell-centred scalar -> u-face.

    a^u_(i+1/2,j) = 0.5 * (a_(i,j) + a_(i+1,j))
    """

    return 0.5 * (a + xp(a))


def scalar_to_v(a):
    """
    Cell-centred scalar -> v-face.

    a^v_(i,j+1/2) = 0.5 * (a_(i,j) + a_(i,j+1))
    """

    return 0.5 * (a + yp(a))


def u_to_center(u):
    """
    u-face velocity -> cell centre.
    """

    return 0.5 * (u + xm(u))


def v_to_center(v):
    """
    v-face velocity -> cell centre.
    """

    return 0.5 * (v + ym(v))


def v_to_u(v):
    """
    Four-point centred interpolation of v to a u-face.

    v^u_(i+1/2,j)
    """

    return 0.25 * (
        v
        + ym(v)
        + xp(v)
        + xp(ym(v))
    )


def u_to_v(u):
    """
    Four-point centred interpolation of u to a v-face.

    u^v_(i,j+1/2)
    """

    return 0.25 * (
        u
        + xm(u)
        + yp(u)
        + yp(xm(u))
    )


# ============================================================================
# Centred derivatives
# ============================================================================

def ddx_center(a):
    return (xp(a) - xm(a)) / (2.0 * p.dx)


def ddy_center(a):
    return (yp(a) - ym(a)) / (2.0 * p.dy)


def ddx_u(a):
    """
    Centred x derivative of a quantity stored at u-points.
    """

    return (xp(a) - xm(a)) / (2.0 * p.dx)


def ddy_u(a):
    """
    Centred y derivative of a quantity stored at u-points.
    """

    return (yp(a) - ym(a)) / (2.0 * p.dy)


def ddx_v(a):
    """
    Centred x derivative of a quantity stored at v-points.
    """

    return (xp(a) - xm(a)) / (2.0 * p.dx)


def ddy_v(a):
    """
    Centred y derivative of a quantity stored at v-points.
    """

    return (yp(a) - ym(a)) / (2.0 * p.dy)


# ============================================================================
# TRSW right-hand side
# ============================================================================

def solve(u, v, xi, gamma):
    """
    Evaluate the semi-discrete TRSW tendencies.

    Prognostic variables:

        u     : x velocity at u-faces
        v     : y velocity at v-faces
        xi    : free-surface displacement at cell centres
        gamma : thermal variable at cell centres

    Returns:

        du_dt, dv_dt, dxi_dt, dgamma_dt
    """

    # ------------------------------------------------------------------
    # Diagnostic layer thickness
    # ------------------------------------------------------------------

    D = p.D_ref + xi

    if np.any(D <= 0.0):
        raise FloatingPointError(
            "Non-positive layer thickness encountered."
        )

    # ------------------------------------------------------------------
    # Momentum advection
    #
    # u_t contains:
    #
    #     -(u u_x + v u_y)
    #
    # v_t contains:
    #
    #     -(u v_x + v v_y)
    # ------------------------------------------------------------------

    v_at_u = v_to_u(v)
    u_at_v = u_to_v(u)

    adv_u = (
        u * ddx_u(u)
        + v_at_u * ddy_u(u)
    )

    adv_v = (
        u_at_v * ddx_v(v)
        + v * ddy_v(v)
    )

    # ------------------------------------------------------------------
    # Coriolis
    #
    # zhat x u = (-v, u)
    #
    # epsilon Du/Dt - f v + ... = 0
    # epsilon Dv/Dt + f u + ... = 0
    # ------------------------------------------------------------------

    coriolis_u = p.f0 * v_at_u
    coriolis_v = p.f0 * u_at_v

    # ------------------------------------------------------------------
    # Thermal pressure force
    #
    # gamma * grad(D gamma)
    #
    # Keep the native TRSW form rather than expanding it.
    # ------------------------------------------------------------------

    Dgamma = D * gamma

    gamma_u = scalar_to_u(gamma)
    gamma_v = scalar_to_v(gamma)

    grad_Dgamma_x_u = (
        xp(Dgamma) - Dgamma
    ) / p.dx

    grad_Dgamma_y_v = (
        yp(Dgamma) - Dgamma
    ) / p.dy

    pressure_u = gamma_u * grad_Dgamma_x_u
    pressure_v = gamma_v * grad_Dgamma_y_v

    # ------------------------------------------------------------------
    # Momentum tendencies
    # ------------------------------------------------------------------

    du_dt = (
        -adv_u
        + coriolis_u / p.epsilon
        - pressure_u / p.epsilon
    )

    dv_dt = (
        -adv_v
        - coriolis_v / p.epsilon
        - pressure_v / p.epsilon
    )

    # ------------------------------------------------------------------
    # Conservative thickness / free-surface equation
    #
    # xi_t = -div(D u)
    #
    # because D = D_ref + xi and D_ref is constant.
    # ------------------------------------------------------------------

    D_u = scalar_to_u(D)
    D_v = scalar_to_v(D)

    flux_x = D_u * u
    flux_y = D_v * v

    div_flux = (
        (flux_x - xm(flux_x)) / p.dx
        + (flux_y - ym(flux_y)) / p.dy
    )

    dxi_dt = -div_flux

    # ------------------------------------------------------------------
    # Material advection of gamma
    #
    # gamma_t + u gamma_x + v gamma_y = 0
    #
    # gamma is cell-centred, so velocities are interpolated to centres.
    # ------------------------------------------------------------------

    u_center = u_to_center(u)
    v_center = v_to_center(v)

    gamma_x = ddx_center(gamma)
    gamma_y = ddy_center(gamma)

    dgamma_dt = -(
        u_center * gamma_x
        + v_center * gamma_y
    )

    return du_dt, dv_dt, dxi_dt, dgamma_dt


# ============================================================================
# Classical RK4
# ============================================================================

def rk4(ts):
    """
    Advance one timestep using classical four-stage RK4.

    ts is the zero-based current time index.
    """

    u0 = p.u[:, :, ts].copy()
    v0 = p.v[:, :, ts].copy()
    xi0 = p.xi[:, :, ts].copy()
    gamma0 = p.gamma[:, :, ts].copy()

    # ------------------------------------------------------------------
    # Stage 1
    # ------------------------------------------------------------------

    ku1, kv1, kxi1, kg1 = solve(
        u0,
        v0,
        xi0,
        gamma0,
    )

    # ------------------------------------------------------------------
    # Stage 2
    # ------------------------------------------------------------------

    ku2, kv2, kxi2, kg2 = solve(
        u0 + 0.5 * p.dt * ku1,
        v0 + 0.5 * p.dt * kv1,
        xi0 + 0.5 * p.dt * kxi1,
        gamma0 + 0.5 * p.dt * kg1,
    )

    # ------------------------------------------------------------------
    # Stage 3
    # ------------------------------------------------------------------

    ku3, kv3, kxi3, kg3 = solve(
        u0 + 0.5 * p.dt * ku2,
        v0 + 0.5 * p.dt * kv2,
        xi0 + 0.5 * p.dt * kxi2,
        gamma0 + 0.5 * p.dt * kg2,
    )

    # ------------------------------------------------------------------
    # Stage 4
    # ------------------------------------------------------------------

    ku4, kv4, kxi4, kg4 = solve(
        u0 + p.dt * ku3,
        v0 + p.dt * kv3,
        xi0 + p.dt * kxi3,
        gamma0 + p.dt * kg3,
    )

    # ------------------------------------------------------------------
    # RK4 combination
    # ------------------------------------------------------------------

    factor = p.dt / 6.0

    p.u[:, :, ts + 1] = (
        u0
        + factor
        * (
            ku1
            + 2.0 * ku2
            + 2.0 * ku3
            + ku4
        )
    )

    p.v[:, :, ts + 1] = (
        v0
        + factor
        * (
            kv1
            + 2.0 * kv2
            + 2.0 * kv3
            + kv4
        )
    )

    p.xi[:, :, ts + 1] = (
        xi0
        + factor
        * (
            kxi1
            + 2.0 * kxi2
            + 2.0 * kxi3
            + kxi4
        )
    )

    p.gamma[:, :, ts + 1] = (
        gamma0
        + factor
        * (
            kg1
            + 2.0 * kg2
            + 2.0 * kg3
            + kg4
        )
    )

    # ------------------------------------------------------------------
    # Completed-step positivity check
    # ------------------------------------------------------------------

    Dnew = p.D_ref + p.xi[:, :, ts + 1]

    if np.any(Dnew <= 0.0):
        raise FloatingPointError(
            f"Non-positive layer thickness at timestep {ts + 1}."
        )