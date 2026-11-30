"""Vectorized NumPy translation of the RK4 shallow-water solver.

The equations and multipliers are translated directly from the supplied
Fortran. Periodic neighbour indexing is implemented with numpy.roll.
"""

import numpy as np
import parameters as p


def solve(uin, vin, hin):
    """Return the u, v, and h tendencies for one state."""
    # Preserve the exact supplied Fortran expressions, including dx/2 and dy/2.
    dx20 = np.float64(0.5) * p.dx
    dy20 = np.float64(0.5) * p.dy
    gdx20 = p.g * dx20
    gdy20 = p.g * dy20
    nudxx = p.nu / (p.dx * p.dx)
    nudyy = p.nu / (p.dy * p.dy)

    # Backward and forward neighbours with periodic wrapping.
    ubx = np.roll(uin, 1, axis=0)
    ufx = np.roll(uin, -1, axis=0)
    uby = np.roll(uin, 1, axis=1)
    ufy = np.roll(uin, -1, axis=1)

    vbx = np.roll(vin, 1, axis=0)
    vfx = np.roll(vin, -1, axis=0)
    vby = np.roll(vin, 1, axis=1)
    vfy = np.roll(vin, -1, axis=1)

    hbx = np.roll(hin, 1, axis=0)
    hfx = np.roll(hin, -1, axis=0)
    hby = np.roll(hin, 1, axis=1)
    hfy = np.roll(hin, -1, axis=1)

    # Continuity-equation flux divergence.
    hx = (hfx * ufx - hbx * ubx) * dx20
    hy = (hfy * vfy - hby * vby) * dy20

    # Momentum advection.
    ux = uin * (ufx - ubx) * dx20
    uy = vin * (ufy - uby) * dy20
    vx = uin * (vfx - vbx) * dx20
    vy = vin * (vfy - vby) * dy20

    # Coriolis, pressure-gradient, and drag terms.
    fv = p.f * vin
    fu = p.f * uin
    gx = (hfx - hbx) * gdx20
    gy = (hfy - hby) * gdy20
    bu = p.vd * uin
    bv = p.vd * vin

    # Horizontal diffusion.
    uxx = (ufx - np.float64(2.0) * uin + ubx) * nudxx
    uyy = (ufy - np.float64(2.0) * uin + uby) * nudyy
    vxx = (vfx - np.float64(2.0) * vin + vbx) * nudxx
    vyy = (vfy - np.float64(2.0) * vin + vby) * nudyy

    hout = -(hx + hy)
    uout = -(ux + uy) + fv - gx - bu + (uxx + uyy)
    vout = -(vx + vy) - fu - gy - bv + (vxx + vyy)
    return uout, vout, hout


def rk4(ts):
    """Advance NumPy time index ``ts`` to ``ts + 1`` with classical RK4."""
    if not 0 <= ts < p.nt - 1:
        raise IndexError(f"ts must be in [0, {p.nt - 2}], got {ts}")

    uo = p.u[:, :, ts]
    vo = p.v[:, :, ts]
    ho = p.h[:, :, ts]
    dt2 = np.float64(0.5) * p.dt
    dt6 = p.dt / np.float64(6.0)

    ku1, kv1, kh1 = solve(uo, vo, ho)
    ku2, kv2, kh2 = solve(uo + ku1 * dt2, vo + kv1 * dt2, ho + kh1 * dt2)
    ku3, kv3, kh3 = solve(uo + ku2 * dt2, vo + kv2 * dt2, ho + kh2 * dt2)
    ku4, kv4, kh4 = solve(uo + ku3 * p.dt, vo + kv3 * p.dt, ho + kh3 * p.dt)

    p.u[:, :, ts + 1] = uo + (ku1 + 2.0 * ku2 + 2.0 * ku3 + ku4) * dt6
    p.v[:, :, ts + 1] = vo + (kv1 + 2.0 * kv2 + 2.0 * kv3 + kv4) * dt6
    p.h[:, :, ts + 1] = ho + (kh1 + 2.0 * kh2 + 2.0 * kh3 + kh4) * dt6
