"""Faithful Python translation of the supplied Fortran 95 RK4 solver.

This version has been regenerated using the definitions in parameters.f95,
whose Python translation is parameters.py. Both the original Fortran modules
`params` and `model_vars` are currently represented by that single module.

The implementation deliberately stays close to the Fortran algorithm and
numerical structure. A separately optimized/vectorized NumPy implementation
can be produced after the fidelity-first translation is established.
"""

import numpy as np
import parameters as p


def rk4(ts):
    """Perform one RK4 step while retaining the Fortran 1-based value of ts."""

    # Fortran: real*8, dimension(1:nx, 1:ny)
    ku1 = np.empty((p.nx, p.ny), dtype=np.float64, order="F")
    ku2 = np.empty((p.nx, p.ny), dtype=np.float64, order="F")
    ku3 = np.empty((p.nx, p.ny), dtype=np.float64, order="F")
    ku4 = np.empty((p.nx, p.ny), dtype=np.float64, order="F")

    kv1 = np.empty((p.nx, p.ny), dtype=np.float64, order="F")
    kv2 = np.empty((p.nx, p.ny), dtype=np.float64, order="F")
    kv3 = np.empty((p.nx, p.ny), dtype=np.float64, order="F")
    kv4 = np.empty((p.nx, p.ny), dtype=np.float64, order="F")

    kh1 = np.empty((p.nx, p.ny), dtype=np.float64, order="F")
    kh2 = np.empty((p.nx, p.ny), dtype=np.float64, order="F")
    kh3 = np.empty((p.nx, p.ny), dtype=np.float64, order="F")
    kh4 = np.empty((p.nx, p.ny), dtype=np.float64, order="F")

    # Fortran: real*8, parameter :: dt6 = dt/6.0, dt2 = dt*0.5
    dt6 = p.dt / np.float64(6.0)
    dt2 = p.dt * np.float64(0.5)

    # Fortran array assignment copies values. NumPy slicing normally creates
    # a view, so explicit copies preserve the relevant Fortran semantics.
    #
    # Fortran u(:,:,ts) -> NumPy u[:,:,ts-1] while ts remains 1-based.
    uo = p.u[:, :, ts - 1].copy(order="F")
    vo = p.v[:, :, ts - 1].copy(order="F")
    ho = p.h[:, :, ts - 1].copy(order="F")

    # RK4 step 1 of 4
    solve(ku1, kv1, kh1, uo, vo, ho)

    # RK4 step 2 of 4
    solve(
        ku2,
        kv2,
        kh2,
        uo + ku1 * dt2,
        vo + kv1 * dt2,
        ho + kh1 * dt2,
    )

    # RK4 step 3 of 4
    solve(
        ku3,
        kv3,
        kh3,
        uo + ku2 * dt2,
        vo + kv2 * dt2,
        ho + kh2 * dt2,
    )

    # RK4 step 4 of 4
    solve(
        ku4,
        kv4,
        kh4,
        uo + ku3 * p.dt,
        vo + kv3 * p.dt,
        ho + kh3 * p.dt,
    )

    # Final RK4 combination.
    un = uo + (
        ku1 + np.float64(2.0) * ku2 + np.float64(2.0) * ku3 + ku4
    ) * dt6

    vn = vo + (
        kv1 + np.float64(2.0) * kv2 + np.float64(2.0) * kv3 + kv4
    ) * dt6

    hn = ho + (
        kh1 + np.float64(2.0) * kh2 + np.float64(2.0) * kh3 + kh4
    ) * dt6

    # Fortran:
    #   u(:,:,ts+1) = un
    # With the Fortran value of ts retained, ts+1 maps to NumPy index ts.
    p.u[:, :, ts] = un
    p.v[:, :, ts] = vn
    p.h[:, :, ts] = hn


def solve(uout, vout, hout, uin, vin, hin):
    """Calculate SWE tendencies, modifying output arrays in place."""

    # Preserve the expressions from the supplied Fortran exactly.
    # In particular, dx20/dy20 are dx/2 and dy/2 in the original source.
    dx20 = np.float64(1.0) / np.float64(2.0) * p.dx
    dy20 = np.float64(1.0) / np.float64(2.0) * p.dy

    gdx20 = p.g * dx20
    gdy20 = p.g * dy20

    nudxx = p.nu / (p.dx * p.dx)
    nudyy = p.nu / (p.dy * p.dy)

    # Keep loop counters logically 1-based, as in the Fortran code.
    for j2 in range(1, p.ny + 1):
        yb, yc, yf = indices(j2, p.ny)

        for i2 in range(1, p.nx + 1):
            xb, xc, xf = indices(i2, p.nx)

            # Convert the Fortran indices to NumPy indices only at access time.
            xb0 = xb - 1
            xc0 = xc - 1
            xf0 = xf - 1
            yb0 = yb - 1
            yc0 = yc - 1
            yf0 = yf - 1
            i0 = i2 - 1
            j0 = j2 - 1

            # Advection terms in continuity and momentum equations.
            hx = (
                hin[xf0, yc0] * uin[xf0, yc0]
                - hin[xb0, yc0] * uin[xb0, yc0]
            ) * dx20

            hy = (
                hin[xc0, yf0] * vin[xc0, yf0]
                - hin[xc0, yb0] * vin[xc0, yb0]
            ) * dy20

            ux = (
                uin[xc0, yc0]
                * (uin[xf0, yc0] - uin[xb0, yc0])
                * dx20
            )

            uy = (
                vin[xc0, yc0]
                * (uin[xc0, yf0] - uin[xc0, yb0])
                * dy20
            )

            vx = (
                uin[xc0, yc0]
                * (vin[xf0, yc0] - vin[xb0, yc0])
                * dx20
            )

            vy = (
                vin[xc0, yc0]
                * (vin[xc0, yf0] - vin[xc0, yb0])
                * dy20
            )

            # Coriolis terms.
            fv = p.f[xc0, yc0] * vin[xc0, yc0]
            fu = p.f[xc0, yc0] * uin[xc0, yc0]

            # Gravity/pressure-gradient terms.
            gx = (hin[xf0, yc0] - hin[xb0, yc0]) * gdx20
            gy = (hin[xc0, yf0] - hin[xc0, yb0]) * gdy20

            # Viscous drag terms.
            bu = p.vd * uin[xc0, yc0]
            bv = p.vd * vin[xc0, yc0]

            # Diffusion terms.
            uxx = (
                uin[xf0, yc0]
                - np.float64(2.0) * uin[xc0, yc0]
                + uin[xb0, yc0]
            ) * nudxx

            uyy = (
                uin[xc0, yf0]
                - np.float64(2.0) * uin[xc0, yc0]
                + uin[xc0, yb0]
            ) * nudyy

            vxx = (
                vin[xf0, yc0]
                - np.float64(2.0) * vin[xc0, yc0]
                + vin[xb0, yc0]
            ) * nudxx

            vyy = (
                vin[xc0, yf0]
                - np.float64(2.0) * vin[xc0, yc0]
                + vin[xc0, yb0]
            ) * nudyy

            # Continuity equation.
            hout[i0, j0] = -(hx + hy)

            # x-momentum equation.
            uout[i0, j0] = -(ux + uy) + fv - gx - bu + (uxx + uyy)

            # y-momentum equation.
            vout[i0, j0] = -(vx + vy) - fu - gy - bv + (vxx + vyy)


def indices(i2, nx_local):
    """Return 1-based neighbour indices with the Fortran periodic wrapping."""

    if i2 == 1:
        xb = nx_local
        xc = i2
        xf = i2 + 1
    elif i2 == nx_local:
        xb = i2 - 1
        xc = i2
        xf = 1
    else:
        xb = i2 - 1
        xc = i2
        xf = i2 + 1

    return xb, xc, xf
