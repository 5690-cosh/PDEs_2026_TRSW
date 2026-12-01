import numpy as np

# ============================================================================
# Grid
# ============================================================================

nx = 64
ny = 64

xmin = -np.pi
xmax = np.pi
ymin = -np.pi
ymax = np.pi

Lx = xmax - xmin
Ly = ymax - ymin

# Genuinely periodic grid: no duplicated endpoint.
dx = Lx / nx
dy = Ly / ny

x = xmin + dx * np.arange(nx, dtype=np.float64)
y = ymin + dy * np.arange(ny, dtype=np.float64)

# C-grid velocity coordinates.
xu = xmin + dx * (np.arange(nx, dtype=np.float64) + 0.5)
yv = ymin + dy * (np.arange(ny, dtype=np.float64) + 0.5)

xx, yy = np.meshgrid(x, y, indexing="ij")

# ============================================================================
# Nondimensional TRSW parameters
# ============================================================================

epsilon = np.float64(0.1)
Fr = np.float64(0.1)

# Constant f-plane.
f0 = np.float64(1.0)

# Flat-bottom reference layer thickness.
D_ref = np.float64(1.0)

# Reference density used if density is supplied as the thermal IC.
rho_ref = np.float64(1025.0)

# ============================================================================
# Time integration
# ============================================================================

dt = np.float64(0.005)
tend = np.float64(10.0)

nt = int(round(tend / dt)) + 1
t = dt * np.arange(nt, dtype=np.float64)

# ============================================================================
# Initial free-surface perturbation
# ============================================================================

xi_amplitude = np.float64(-0.01)
xi_sigma = np.float64(0.75)

# ============================================================================
# Initial thermal perturbation
#
# Exactly one representation is selected through thermal_input_mode:
#
#   "rho"
#   "theta_rho"
#   "gamma"
#
# theta_rho = (rho_ref - rho) / rho_ref
# theta      = theta_rho / Fr**2
# gamma      = sqrt(theta_rho) / Fr
# ============================================================================

thermal_input_mode = "theta_rho"

theta_rho_ref = np.float64(0.01)
theta_rho_amplitude = np.float64(0.001)

# ============================================================================
# Output
# ============================================================================

fname = "trsw_cgrid_periodic.nc"

# ============================================================================
# Prognostic arrays
#
# All arrays have the same index dimensions, but their physical locations differ:
#
# xi[i,j], gamma[i,j] : cell centres
# u[i,j]               : u_(i+1/2,j)
# v[i,j]               : v_(i,j+1/2)
# ============================================================================

u = np.empty((nx, ny, nt), dtype=np.float64)
v = np.empty((nx, ny, nt), dtype=np.float64)
xi = np.empty((nx, ny, nt), dtype=np.float64)
gamma = np.empty((nx, ny, nt), dtype=np.float64)