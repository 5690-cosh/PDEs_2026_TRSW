"""Vectorized NumPy translation of initializer.f95."""

import numpy as np
import parameters as p


def meshgrid2d(x, y, x2, y2):
    """Reproduce the supplied Fortran SPREAD assignments in place.

    The original assignments are conformable only when len(x) == len(y), as in
    the supplied 101 x 101 model.
    """
    if x.size != y.size or x2.shape != (x.size, y.size) or y2.shape != x2.shape:
        raise ValueError("The original Fortran SPREAD assignments require nx == ny")

    # Fortran: x2 = spread(x, 1, size(y)); y2 = spread(y, 2, size(x))
    x2[...] = x[np.newaxis, :]
    y2[...] = y[:, np.newaxis]


def init():
    """Initialize coordinates, grids, Coriolis field, and the first state."""
    p.x[...] = p.xstart + p.dx * np.arange(p.nx, dtype=np.float64)
    p.y[...] = p.ystart + p.dy * np.arange(p.ny, dtype=np.float64)
    p.t[...] = p.tstart + p.dt * np.arange(p.nt, dtype=np.float64)

    meshgrid2d(p.x, p.y, p.xx, p.yy)

    # Fortran: f(:, i1) = 2*omega*sin(pi*y(i1)/Ly)
    p.f[...] = (
        np.float64(2.0) * p.omega * np.sin(p.pi * p.y / p.Ly)
    )[np.newaxis, :]

    print("Initialized dimensions!")

    p.u[:, :, 0] = np.float64(0.0)
    p.v[:, :, 0] = np.float64(0.0)
    p.h[:, :, 0] = p.H0 - p.perturb * np.exp(-(p.xx**2 + p.yy**2))

    print("Initialized Variables!")
