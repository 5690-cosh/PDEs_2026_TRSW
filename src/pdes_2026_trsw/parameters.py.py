"""Faithful Python translation of parameters.f95.

This file translates both Fortran modules contained in parameters.f95:
`params` and `model_vars`.  The constants retain float64-style numerical
values, and the model arrays retain the original Fortran shapes.

Note: the original project uses `use params` / `use model_vars`. Existing
Python translations may therefore eventually be split into params.py and
model_vars.py, or adjusted to import this combined module. For this requested
translation both source modules are kept together in parameters.py.
"""

import numpy as np

# ============================================================================
# Fortran module: params
# ============================================================================

# Number of points in x and y directions
nx = 101
ny = 101

# Number of time steps
nt = 10001

# Start and end points for x axis
xstart = np.float64(-5.0)
xend = np.float64(5.0)

# Start and end points for y axis
ystart = np.float64(-6.0)
yend = np.float64(6.0)

# Start and end points for time
tstart = np.float64(0.0)
tend = np.float64(1000.0)

# x and y axis lengths
Lx = np.float64(xend - xstart)
Ly = np.float64(yend - ystart)

# Time interval length
Lt = np.float64(tend - tstart)

# Spatial grid lengths
# Equivalent to Fortran: Lx/float(nx-1), Ly/float(ny-1)
dx = np.float64(Lx / np.float64(nx - 1))
dy = np.float64(Ly / np.float64(ny - 1))

# Time step
dt = np.float64(Lt / np.float64(nt - 1))

# Gravity
g = np.float64(9.8065)

# Pi value: faithful counterpart of 4.0*atan(1.0)
pi = np.float64(4.0 * np.arctan(np.float64(1.0)))

# Base height
H0 = np.float64(1.0)

# Rotation parameter, omega
omega = np.float64(1.0e-1)

# Viscous drag coefficient
vd = np.float64(1.0e-3)

# Viscosity of the fluid
nu = np.float64(1.5e-5)

# Perturbation
perturb = np.float64(0.01)

# File name to save data
fname = "datas_large_rotation.nc"


# ============================================================================
# Fortran module: model_vars
# ============================================================================
#
# The Fortran declarations allocate these arrays statically. np.empty is used
# rather than np.zeros because uninitialised Fortran arrays do not, in general,
# have guaranteed zero values. The shapes match the Fortran declarations.
#
# order="F" preserves Fortran-style column-major memory layout as closely as
# practical, while ordinary NumPy indexing remains zero-based.

# x, y, and time variables
x = np.empty((nx,), dtype=np.float64, order="F")
y = np.empty((ny,), dtype=np.float64, order="F")
t = np.empty((nt,), dtype=np.float64, order="F")

# x, y grids
xx = np.empty((nx, ny), dtype=np.float64, order="F")
yy = np.empty((nx, ny), dtype=np.float64, order="F")

# u, v, h
u = np.empty((nx, ny, nt), dtype=np.float64, order="F")
v = np.empty((nx, ny, nt), dtype=np.float64, order="F")
h = np.empty((nx, ny, nt), dtype=np.float64, order="F")

# Coriolis matrix
f = np.empty((nx, ny), dtype=np.float64, order="F")
