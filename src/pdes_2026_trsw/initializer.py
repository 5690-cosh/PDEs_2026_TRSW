import numpy as np
import parameters as p


def initial_theta_rho():
    """
    Smooth doubly-periodic relative-density-contrast field.

    theta_rho = theta_ref
              + A cos(2*pi*x/Lx) cos(2*pi*y/Ly)
    """

    return (
        p.theta_rho_ref
        + p.theta_rho_amplitude
        * np.cos(2.0 * np.pi * (p.xx - p.xmin) / p.Lx)
        * np.cos(2.0 * np.pi * (p.yy - p.ymin) / p.Ly)
    )


def thermal_initial_condition():
    """
    Construct gamma_0 from the selected thermal representation.

    Definitions:

        theta_rho = (rho_ref - rho) / rho_ref

        theta = theta_rho / Fr**2

        gamma = sqrt(theta)
              = sqrt(theta_rho) / Fr
    """

    theta_rho = initial_theta_rho()

    if p.thermal_input_mode == "theta_rho":

        if np.any(theta_rho < 0.0):
            raise ValueError(
                "theta_rho must be non-negative everywhere."
            )

        gamma0 = np.sqrt(theta_rho) / p.Fr

    elif p.thermal_input_mode == "rho":

        # Construct a density field corresponding to the same
        # verification thermal perturbation.
        rho0 = p.rho_ref * (1.0 - theta_rho)

        theta_from_rho = (
            p.rho_ref - rho0
        ) / p.rho_ref

        if np.any(theta_from_rho < 0.0):
            raise ValueError(
                "Density field produces negative theta_rho."
            )

        gamma0 = np.sqrt(theta_from_rho) / p.Fr

    elif p.thermal_input_mode == "gamma":

        # For the first verification problem, construct gamma from
        # the same smooth periodic thermal field.
        gamma0 = np.sqrt(theta_rho) / p.Fr

    else:
        raise ValueError(
            "thermal_input_mode must be "
            "'rho', 'theta_rho', or 'gamma'."
        )

    return gamma0


def init():
    """
    Initialise the flat-bottom periodic TRSW model.
    """

    # ------------------------------------------------------------------
    # Initial velocity
    # ------------------------------------------------------------------

    p.u[:, :, 0] = 0.0
    p.v[:, :, 0] = 0.0

    # ------------------------------------------------------------------
    # Gaussian free-surface perturbation
    # ------------------------------------------------------------------

    r2 = p.xx**2 + p.yy**2

    p.xi[:, :, 0] = (
        p.xi_amplitude
        * np.exp(-r2 / p.xi_sigma**2)
    )

    # ------------------------------------------------------------------
    # Thermal field
    # ------------------------------------------------------------------

    p.gamma[:, :, 0] = thermal_initial_condition()

    # ------------------------------------------------------------------
    # Positivity check
    # ------------------------------------------------------------------

    D0 = p.D_ref + p.xi[:, :, 0]

    if np.any(D0 <= 0.0):
        raise ValueError(
            "Initial condition produces non-positive layer thickness."
        )

    print("TRSW initial conditions created.")
    print("Minimum initial D =", np.min(D0))
    print("Maximum initial D =", np.max(D0))
    print("Minimum gamma =", np.min(p.gamma[:, :, 0]))
    print("Maximum gamma =", np.max(p.gamma[:, :, 0]))