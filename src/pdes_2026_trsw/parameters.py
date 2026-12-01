"""Shared configuration and prognostic storage for the periodic C-grid TRSW model.

Internal history ordering is (x, y, time).  Only u, v, xi and gamma are
prognostic.  Diagnostic histories are deliberately not allocated here.
"""
import numpy as np

# Grid: unique periodic points; no duplicated endpoint.
nx = 64
ny = 64
xmin, xmax = -np.pi, np.pi
ymin, ymax = -np.pi, np.pi
Lx, Ly = xmax - xmin, ymax - ymin
dx, dy = Lx / nx, Ly / ny
x = xmin + dx * np.arange(nx, dtype=np.float64)
y = ymin + dy * np.arange(ny, dtype=np.float64)
xu = xmin + dx * (np.arange(nx, dtype=np.float64) + 0.5)
yv = ymin + dy * (np.arange(ny, dtype=np.float64) + 0.5)
xx, yy = np.meshgrid(x, y, indexing="ij")

# Nondimensional TRSW parameters.
epsilon = np.float64(0.1)
Fr = np.float64(0.1)
f0 = np.float64(1.0)
D_ref = np.float64(1.0)
rho_ref = np.float64(1025.0)

# Time integration.
dt = np.float64(0.005)
tend = np.float64(10.0)
nt = int(round(tend / dt)) + 1
t = dt * np.arange(nt, dtype=np.float64)

# Initial free-surface displacement.
xi_amplitude = np.float64(-0.01)
xi_sigma = np.float64(0.75)

# Thermal initial condition.  The mode chooses exactly one representation.
# theta_rho=(rho_ref-rho)/rho_ref, theta=gamma**2=theta_rho/Fr**2.
thermal_input_mode = "theta_rho"  # one of: "rho", "theta_rho", "gamma"
theta_rho_ref = np.float64(0.01)
theta_rho_amplitude = np.float64(0.001)

# Revised diagnostic configuration.  The absolute floor prevents roundoff-scale
# gradients from acquiring a direction; the relative term is field-scale aware.
diagnostic_gradient_relative_tolerance = np.float64(1.0e-10)
diagnostic_gradient_absolute_tolerance = np.float64(1.0e-14)

# Output.
fname = "trsw_cgrid_periodic.nc"

# Prognostic histories.  Physical locations:
# xi[i,j], gamma[i,j] at scalar centres; u[i,j]=u_(i+1/2,j);
# v[i,j]=v_(i,j+1/2).
u = np.empty((nx, ny, nt), dtype=np.float64)
v = np.empty((nx, ny, nt), dtype=np.float64)
xi = np.empty((nx, ny, nt), dtype=np.float64)
gamma = np.empty((nx, ny, nt), dtype=np.float64)