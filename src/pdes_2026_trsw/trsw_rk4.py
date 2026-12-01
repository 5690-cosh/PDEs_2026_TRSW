"""Semi-discrete TRSW equations and classical RK4 on a periodic Arakawa C-grid."""

import numpy as np
from . import parameters as p


def xp(a):
    return np.roll(a, -1, axis=0)


def xm(a):
    return np.roll(a, 1, axis=0)


def yp(a):
    return np.roll(a, -1, axis=1)


def ym(a):
    return np.roll(a, 1, axis=1)


def scalar_to_u(a):
    return 0.5 * (a + xp(a))


def scalar_to_v(a):
    return 0.5 * (a + yp(a))


def u_to_center(u):
    return 0.5 * (u + xm(u))


def v_to_center(v):
    return 0.5 * (v + ym(v))


def v_to_u(v):
    return 0.25 * (
        v
        + ym(v)
        + xp(v)
        + xp(ym(v))
    )


def u_to_v(u):
    return 0.25 * (
        u
        + xm(u)
        + yp(u)
        + yp(xm(u))
    )


def ddx_center(a):
    return (xp(a) - xm(a)) / (2.0 * p.dx)


def ddy_center(a):
    return (yp(a) - ym(a)) / (2.0 * p.dy)


def ddx_u(a):
    return (xp(a) - xm(a)) / (2.0 * p.dx)


def ddy_u(a):
    return (yp(a) - ym(a)) / (2.0 * p.dy)


def ddx_v(a):
    return (xp(a) - xm(a)) / (2.0 * p.dx)


def ddy_v(a):
    return (yp(a) - ym(a)) / (2.0 * p.dy)


def solve(u, v, xi, gamma):
    """Return tendencies for the prognostic state (u, v, xi, gamma)."""

    D = p.D_ref + xi

    if not np.all(np.isfinite(D)) or np.any(D <= 0.0):
        raise FloatingPointError(
            "non-positive or non-finite layer thickness"
        )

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

    # epsilon Du/Dt + f zhat x u + gamma grad(D gamma) = 0.
    Dgamma = D * gamma

    pressure_u = (
        scalar_to_u(gamma)
        * (xp(Dgamma) - Dgamma)
        / p.dx
    )

    pressure_v = (
        scalar_to_v(gamma)
        * (yp(Dgamma) - Dgamma)
        / p.dy
    )

    du_dt = (
        -adv_u
        + p.f0 * v_at_u / p.epsilon
        - pressure_u / p.epsilon
    )

    dv_dt = (
        -adv_v
        - p.f0 * u_at_v / p.epsilon
        - pressure_v / p.epsilon
    )

    # Conservative thickness equation.
    flux_x = scalar_to_u(D) * u
    flux_y = scalar_to_v(D) * v

    dxi_dt = -(
        (flux_x - xm(flux_x)) / p.dx
        + (flux_y - ym(flux_y)) / p.dy
    )

    # Material conservation of gamma.
    dgamma_dt = -(
        u_to_center(u) * ddx_center(gamma)
        + v_to_center(v) * ddy_center(gamma)
    )

    return (
        du_dt,
        dv_dt,
        dxi_dt,
        dgamma_dt,
    )

def rk4(ts):
    """Advance history record ts to ts+1 with classical four-stage RK4."""

    u0 = p.u[:, :, ts].copy()
    v0 = p.v[:, :, ts].copy()
    x0 = p.xi[:, :, ts].copy()
    g0 = p.gamma[:, :, ts].copy()

    k1 = solve(
        u0,
        v0,
        x0,
        g0,
    )

    k2 = solve(
        u0 + 0.5 * p.dt * k1[0],
        v0 + 0.5 * p.dt * k1[1],
        x0 + 0.5 * p.dt * k1[2],
        g0 + 0.5 * p.dt * k1[3],
    )

    k3 = solve(
        u0 + 0.5 * p.dt * k2[0],
        v0 + 0.5 * p.dt * k2[1],
        x0 + 0.5 * p.dt * k2[2],
        g0 + 0.5 * p.dt * k2[3],
    )

    k4 = solve(
        u0 + p.dt * k3[0],
        v0 + p.dt * k3[1],
        x0 + p.dt * k3[2],
        g0 + p.dt * k3[3],
    )

    factor = p.dt / 6.0

    p.u[:, :, ts + 1] = (
        u0
        + factor
        * (
            k1[0]
            + 2.0 * k2[0]
            + 2.0 * k3[0]
            + k4[0]
        )
    )

    p.v[:, :, ts + 1] = (
        v0
        + factor
        * (
            k1[1]
            + 2.0 * k2[1]
            + 2.0 * k3[1]
            + k4[1]
        )
    )

    p.xi[:, :, ts + 1] = (
        x0
        + factor
        * (
            k1[2]
            + 2.0 * k2[2]
            + 2.0 * k3[2]
            + k4[2]
        )
    )

    p.gamma[:, :, ts + 1] = (
        g0
        + factor
        * (
            k1[3]
            + 2.0 * k2[3]
            + 2.0 * k3[3]
            + k4[3]
        )
    )

    if (
        not np.all(np.isfinite(p.u[:, :, ts + 1]))
        or not np.all(np.isfinite(p.v[:, :, ts + 1]))
    ):
        raise FloatingPointError(
            f"non-finite velocity at timestep {ts + 1}"
        )

    Dnew = p.D_ref + p.xi[:, :, ts + 1]

    if (
        not np.all(np.isfinite(Dnew))
        or np.any(Dnew <= 0.0)
    ):
        raise FloatingPointError(
            f"non-positive or non-finite thickness at timestep {ts + 1}"
        )

    