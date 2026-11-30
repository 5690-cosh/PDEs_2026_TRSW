"""Parameters and shared model state translated directly from parameters.f95."""

from pathlib import Path
import numpy as np

# Grid and time sizes
nx = 101
ny = 101
nt = 10001

# Domain and time limits
xstart = np.float64(-5.0)
xend = np.float64(5.0)
ystart = np.float64(-6.0)
yend = np.float64(6.0)
tstart = np.float64(0.0)
tend = np.float64(1000.0)

Lx = np.float64(xend - xstart)
Ly = np.float64(yend - ystart)
Lt = np.float64(tend - tstart)

dx = np.float64(Lx / (nx - 1))
dy = np.float64(Ly / (ny - 1))
dt = np.float64(Lt / (nt - 1))

# Physical constants
g = np.float64(9.8065)
pi = np.float64(4.0 * np.arctan(1.0))
H0 = np.float64(1.0)
omega = np.float64(1.0e-1)
vd = np.float64(1.0e-3)
nu = np.float64(1.5e-5)
perturb = np.float64(0.01)

# Output settings
fname = Path("datas_large_rotation.nc")

# Coordinates and grids. These are populated by initializer.init().
x = np.empty(nx, dtype=np.float64)
y = np.empty(ny, dtype=np.float64)
t = np.empty(nt, dtype=np.float64)
xx = np.empty((nx, ny), dtype=np.float64)
yy = np.empty((nx, ny), dtype=np.float64)

# Full history, preserving the Fortran model design.
u = np.empty((nx, ny, nt), dtype=np.float64)
v = np.empty((nx, ny, nt), dtype=np.float64)
h = np.empty((nx, ny, nt), dtype=np.float64)
f = np.empty((nx, ny), dtype=np.float64)
