"""Faithful Python translation of initializer.f95.

This version preserves the original Fortran initialization order, formulas,
array shapes, and 1-based-to-0-based indexing correspondence. The original
Fortran modules `params` and `model_vars` are represented by parameters.py.
"""

import numpy as np
import parameters as p


def init():
    """Initialize dimensions, grids, Coriolis parameter, and model state."""

    # Fortran: do i1 = 1, nx
    #              x(i1) = xstart + dx*float(i1-1)
    #          end do
    for i1 in range(1, p.nx + 1):
        p.x[i1 - 1] = p.xstart + p.dx * np.float64(i1 - 1)

    # Fortran: do i1 = 1, ny
    for i1 in range(1, p.ny + 1):
        p.y[i1 - 1] = p.ystart + p.dy * np.float64(i1 - 1)

    # Initializing the 2D meshgrid.
    meshgrid2d(p.x, p.y, p.xx, p.yy, p.nx, p.ny)

    # Fortran: do i1 = 1, nt
    for i1 in range(1, p.nt + 1):
        p.t[i1 - 1] = p.tstart + p.dt * np.float64(i1 - 1)

    # Set up the Coriolis matrix.
    # Fortran:
    #   do i1 = 1, ny
    #       f(:, i1) = 2.0*omega*sin(pi*y(i1)/Ly)
    #   end do
    for i1 in range(1, p.ny + 1):
        p.f[:, i1 - 1] = (
            np.float64(2.0)
            * p.omega
            * np.sin(p.pi * p.y[i1 - 1] / p.Ly)
        )

    print("Initialized dimensions!")

    # Initialize model variables at the first Fortran timestep.
    # Fortran u(:,:,1), v(:,:,1), h(:,:,1) correspond to NumPy index 0.
    p.u[:, :, 0] = np.float64(0.0)
    p.v[:, :, 0] = np.float64(0.0)
    p.h[:, :, 0] = p.H0 - p.perturb * np.exp(
        -(p.xx ** np.float64(2.0) + p.yy ** np.float64(2.0))
    )

    print("Initialized Variables!")


def meshgrid2d(x, y, x2, y2, nx, ny):
    """Faithful counterpart of the Fortran meshgrid2d subroutine.

    The output arrays are modified in place, corresponding to INTENT(OUT).
    The resulting shapes are (nx, ny), matching the Fortran declarations.
    """

    # Fortran:
    #   x2 = spread(x, 1, size(y))
    #   y2 = spread(y, 2, size(x))
    #
    # Literal SPREAD semantics are retained. Because nx == ny in the supplied
    # model, both assignments conform even though SPREAD inserts dimensions in
    # opposite positions:
    #   x2(i,j) = x(j)
    #   y2(i,j) = y(i)
    for j in range(ny):
        for i in range(nx):
            x2[i, j] = x[j]
            y2[i, j] = y[i]
