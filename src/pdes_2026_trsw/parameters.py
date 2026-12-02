"""Configuration and prognostic histories for the bounded solid-wall TRSW model."""

import numpy as np


# ---------------------------------------------------------------------
# Bounded rectangular basin.
# ---------------------------------------------------------------------

nx = 64
ny = 64

xmin = -np.pi
xmax = np.pi

ymin = -np.pi
ymax = np.pi

Lx = xmax - xmin
Ly = ymax - ymin

dx = Lx / nx
dy = Ly / ny


# ---------------------------------------------------------------------
# Bounded Arakawa C-grid coordinates.
#
# Scalar variables are located half a cell inside the physical walls.
#
# u faces include the west and east walls.
#
# v faces include the south and north walls.
# ---------------------------------------------------------------------

x = (
    xmin
    + (
        np.arange(
            nx,
            dtype=float,
        )
        + 0.5
    )
    * dx
)

y = (
    ymin
    + (
        np.arange(
            ny,
            dtype=float,
        )
        + 0.5
    )
    * dy
)

xu = (
    xmin
    + np.arange(
        nx + 1,
        dtype=float,
    )
    * dx
)

yv = (
    ymin
    + np.arange(
        ny + 1,
        dtype=float,
    )
    * dy
)

xx, yy = np.meshgrid(
    x,
    y,
    indexing="ij",
)


# ---------------------------------------------------------------------
# Nondimensional physical parameters.
# ---------------------------------------------------------------------

epsilon = np.float64(
    0.1
)

Fr = np.float64(
    0.1
)

f0 = np.float64(
    1.0
)

D_ref = np.float64(
    1.0
)

rho_ref = np.float64(
    1025.0
)


# ---------------------------------------------------------------------
# Time integration.
# ---------------------------------------------------------------------

dt = np.float64(
    0.005
)

tend = np.float64(
    10.0
)

nt = (
    int(
        round(
            tend / dt
        )
    )
    + 1
)

t = (
    dt
    * np.arange(
        nt,
        dtype=float,
    )
)

terminal_diagnostic_interval = 20


# ---------------------------------------------------------------------
# Initial free-surface displacement.
# ---------------------------------------------------------------------

xi_amplitude = np.float64(
    -0.01
)

xi_sigma = np.float64(
    0.75
)


# ---------------------------------------------------------------------
# Initial physical relative-density contrast.
#
# theta_rho =
#
#     (rho_ref - rho) / rho_ref
#
# theta =
#
#     gamma**2
#
# theta_rho =
#
#     Fr**2 * theta
# ---------------------------------------------------------------------

theta_rho_ref = np.float64(
    0.01
)

theta_rho_amplitude = np.float64(
    0.001
)


# ---------------------------------------------------------------------
# Fixed connected geometric thermal trace.
#
# C_theta is the single model-buoyancy value on the entire connected
# geometric boundary.
#
# C_gamma is its unique positive square root.
#
# These are supplied to wall-aware scalar stencils. They are not
# imposed by overwriting boundary-adjacent cell-centred gamma values.
# ---------------------------------------------------------------------

C_theta = np.float64(
    theta_rho_ref
    / Fr**2
)

C_gamma = np.float64(
    np.sqrt(
        C_theta
    )
)


# ---------------------------------------------------------------------
# Gradient-direction tolerances used by the misalignment diagnostic.
# ---------------------------------------------------------------------

diagnostic_gradient_relative_tolerance = np.float64(
    1.0e-10
)

diagnostic_gradient_absolute_tolerance = np.float64(
    1.0e-14
)


# ---------------------------------------------------------------------
# Output filename.
# ---------------------------------------------------------------------

fname = (
    "trsw_cgrid_solid_wall.nc"
)


# ---------------------------------------------------------------------
# Prognostic history arrays.
#
# Internal array ordering:
#
#     scalar fields : (x, y, time)
#
#     u             : (x_u, y, time)
#
#     v             : (x, y_v, time)
#
# The explicit outer u and v faces coincide with the physical walls.
# ---------------------------------------------------------------------

u = np.empty(
    (
        nx + 1,
        ny,
        nt,
    ),
    dtype=float,
)

v = np.empty(
    (
        nx,
        ny + 1,
        nt,
    ),
    dtype=float,
)

xi = np.empty(
    (
        nx,
        ny,
        nt,
    ),
    dtype=float,
)

gamma = np.empty(
    (
        nx,
        ny,
        nt,
    ),
    dtype=float,
)


