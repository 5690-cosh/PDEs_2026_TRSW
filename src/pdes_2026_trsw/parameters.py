"""Shared configuration and prognostic storage for the solid-wall C-grid TRSW model.

Internal history ordering is (x, y, time). Scalars are (nx, ny), u is
(nx+1, ny), and v is (nx, ny+1). Only u, v, xi and gamma are prognostic.
"""

import numpy as np


# Closed rectangular basin and bounded C-grid.
nx = 64
ny = 64

xmin, xmax = -np.pi, np.pi
ymin, ymax = -np.pi, np.pi

Lx = xmax - xmin
Ly = ymax - ymin

dx = Lx / nx
dy = Ly / ny


# Scalar centres, wall-normal face coordinates, and scalar mesh.
x = xmin + dx * (
    np.arange(nx, dtype=np.float64) + 0.5
)

y = ymin + dy * (
    np.arange(ny, dtype=np.float64) + 0.5
)

# u is defined on vertical faces, including the west/east walls.
xu = xmin + dx * np.arange(
    nx + 1,
    dtype=np.float64,
)

# v is defined on horizontal faces, including the south/north walls.
yv = ymin + dy * np.arange(
    ny + 1,
    dtype=np.float64,
)

xx, yy = np.meshgrid(
    x,
    y,
    indexing="ij",
)


# ---------------------------------------------------------------------
# Nondimensional TRSW parameters.
# These values are preserved from the authoritative periodic model.
# ---------------------------------------------------------------------

epsilon = np.float64(0.1)
Fr = np.float64(0.1)
f0 = np.float64(1.0)

D_ref = np.float64(1.0)

rho_ref = np.float64(1025.0)


# ---------------------------------------------------------------------
# Time integration.
# ---------------------------------------------------------------------

dt = np.float64(0.005)

tend = np.float64(10.0)

nt = int(
    round(tend / dt)
) + 1

t = dt * np.arange(
    nt,
    dtype=np.float64,
)

terminal_diagnostic_interval = 20


# ---------------------------------------------------------------------
# Initial free-surface displacement.
# ---------------------------------------------------------------------

xi_amplitude = np.float64(-0.01)

xi_sigma = np.float64(0.75)


# ---------------------------------------------------------------------
# Thermal initial condition.
#
# theta_rho = (rho_ref - rho) / rho_ref
#
# theta = gamma**2
#
# theta_rho = Fr**2 * theta
#
# therefore
#
# gamma = sqrt(theta_rho) / Fr
# ---------------------------------------------------------------------

thermal_input_mode = "theta_rho"
# Allowed values:
#     "rho"
#     "theta_rho"
#     "gamma"

theta_rho_ref = np.float64(0.01)

theta_rho_amplitude = np.float64(0.001)


# ---------------------------------------------------------------------
# Fixed connected thermal boundary trace.
#
# The solid-wall thermal boundary condition is
#
#     n_hat x grad(theta) = 0
#
# so theta is constant tangentially around the connected boundary.
#
# The implementation uses the initial boundary value as a fixed
# geometric boundary trace rather than projecting the prognostic
# gamma field at every RK4 stage.
# ---------------------------------------------------------------------

C_theta = np.float64(
    theta_rho_ref / Fr**2
)

C_gamma = np.float64(
    np.sqrt(C_theta)
)


# ---------------------------------------------------------------------
# Diagnostic angle tolerances.
# ---------------------------------------------------------------------

diagnostic_gradient_relative_tolerance = np.float64(
    1.0e-10
)

diagnostic_gradient_absolute_tolerance = np.float64(
    1.0e-14
)


# ---------------------------------------------------------------------
# Output.
# ---------------------------------------------------------------------

fname = "trsw_cgrid_solid_wall.nc"


# ---------------------------------------------------------------------
# Prognostic histories.
#
# Scalar fields:
#
#     xi[i, j]
#     gamma[i, j]
#
# are located at cell centres.
#
# Velocity fields:
#
#     u[i, j] = u_(i-1/2, j)
#
# is located on vertical faces, including the west/east walls.
#
#     v[i, j] = v_(i, j-1/2)
#
# is located on horizontal faces, including the south/north walls.
#
# Internal history ordering remains:
#
#     (x, y, time)
#
# Diagnostic histories are deliberately not allocated here.
# ---------------------------------------------------------------------

u = np.empty(
    (
        nx + 1,
        ny,
        nt,
    ),
    dtype=np.float64,
)

v = np.empty(
    (
        nx,
        ny + 1,
        nt,
    ),
    dtype=np.float64,
)

xi = np.empty(
    (
        nx,
        ny,
        nt,
    ),
    dtype=np.float64,
)

gamma = np.empty(
    (
        nx,
        ny,
        nt,
    ),
    dtype=np.float64,
)