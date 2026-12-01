"""Initial conditions for the doubly-periodic, flat-bottom TRSW model."""

import numpy as np
from . import parameters as p


def initial_theta_rho():
    """Smooth periodic physical relative-density contrast."""
    return (
        p.theta_rho_ref
        + p.theta_rho_amplitude
        * np.cos(2.0 * np.pi * (p.xx - p.xmin) / p.Lx)
        * np.cos(2.0 * np.pi * (p.yy - p.ymin) / p.Ly)
    )


def thermal_initial_condition():
    """Construct gamma_0 from exactly one selected thermal representation."""
    theta_rho = initial_theta_rho()
    mode = p.thermal_input_mode

    if mode == "theta_rho":
        supplied = theta_rho

        if np.any(supplied < 0.0):
            raise ValueError("theta_rho must be non-negative everywhere")

        gamma0 = np.sqrt(supplied) / p.Fr

    elif mode == "rho":
        rho0 = p.rho_ref * (1.0 - theta_rho)
        supplied = (p.rho_ref - rho0) / p.rho_ref

        if np.any(supplied < 0.0):
            raise ValueError("density produces negative theta_rho")

        gamma0 = np.sqrt(supplied) / p.Fr

    elif mode == "gamma":
        gamma0 = np.sqrt(theta_rho) / p.Fr

    else:
        raise ValueError(
            "thermal_input_mode must be 'rho', 'theta_rho', or 'gamma'"
        )

    if not np.all(np.isfinite(gamma0)):
        raise ValueError("initial gamma contains non-finite values")

    return gamma0
def init():
    """Populate the first prognostic record and validate positive thickness."""

    p.u[:, :, 0] = 0.0
    p.v[:, :, 0] = 0.0

    r2 = p.xx**2 + p.yy**2

    p.xi[:, :, 0] = (
        p.xi_amplitude
        * np.exp(-r2 / p.xi_sigma**2)
    )

    p.gamma[:, :, 0] = thermal_initial_condition()

    D0 = p.D_ref + p.xi[:, :, 0]

    if not np.all(np.isfinite(D0)) or np.any(D0 <= 0.0):
        raise ValueError(
            "initial condition produces non-positive layer thickness"
        )

    print("TRSW initial conditions created.")
    print(
        "Initial D range:",
        float(D0.min()),
        float(D0.max()),
    )
    print(
        "Initial gamma range:",
        float(p.gamma[:, :, 0].min()),
        float(p.gamma[:, :, 0].max()),
    )