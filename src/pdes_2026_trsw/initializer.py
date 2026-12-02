"""Wall-compatible initial conditions for the closed-basin TRSW model."""

import numpy as np

import parameters as p
from solid_wall_operators import enforce_impermeability


def initial_theta_rho():
    """Smooth field with fixed trace theta_rho_ref on every geometric wall."""

    return (
        p.theta_rho_ref
        + p.theta_rho_amplitude
        * np.sin(
            np.pi
            * (p.xx - p.xmin)
            / p.Lx
        )
        * np.sin(
            np.pi
            * (p.yy - p.ymin)
            / p.Ly
        )
    )


def thermal_initial_condition():
    """Construct the initial prognostic thermal field gamma."""

    theta_rho = initial_theta_rho()

    mode = p.thermal_input_mode

    if mode == "theta_rho":
        supplied = theta_rho

    elif mode == "rho":
        rho0 = (
            p.rho_ref
            * (1.0 - theta_rho)
        )

        supplied = (
            p.rho_ref - rho0
        ) / p.rho_ref

    elif mode == "gamma":
        supplied = theta_rho

    else:
        raise ValueError(
            "thermal_input_mode must be "
            "'rho', 'theta_rho', or 'gamma'"
        )

    if (
        np.any(supplied < 0.0)
        or not np.all(
            np.isfinite(supplied)
        )
    ):
        raise ValueError(
            "initial relative-density contrast "
            "must be finite and non-negative"
        )

    gamma0 = (
        np.sqrt(supplied)
        / p.Fr
    )

    if (
        not np.all(
            np.isfinite(gamma0)
        )
        or np.any(gamma0 < 0.0)
    ):
        raise ValueError(
            "initial gamma must be finite "
            "and non-negative"
        )

    return gamma0


def init():
    """Initialize the solid-wall TRSW prognostic fields."""

    # -------------------------------------------------------------
    # Initial velocity.
    #
    # The model starts from rest.
    # -------------------------------------------------------------

    p.u[:, :, 0] = 0.0
    p.v[:, :, 0] = 0.0

    # Explicitly enforce
    #
    #     n_hat . u = 0
    #
    # on the physical walls.
    p.u[:, :, 0], p.v[:, :, 0] = (
        enforce_impermeability(
            p.u[:, :, 0],
            p.v[:, :, 0],
            copy=False,
        )
    )


    # -------------------------------------------------------------
    # Initial free-surface displacement.
    #
    # Preserve the Gaussian perturbation used by the authoritative
    # periodic implementation.
    # -------------------------------------------------------------

    r2 = (
        p.xx**2
        + p.yy**2
    )

    p.xi[:, :, 0] = (
        p.xi_amplitude
        * np.exp(
            -r2
            / p.xi_sigma**2
        )
    )


    # -------------------------------------------------------------
    # Initial thermal field.
    #
    # theta_rho =
    #
    #     theta_rho_ref
    #     + theta_rho_amplitude
    #       sin(pi (x-xmin)/Lx)
    #       sin(pi (y-ymin)/Ly)
    #
    # The sine factors vanish on every geometric wall, giving
    #
    #     theta_rho | boundary = theta_rho_ref.
    #
    # Since
    #
    #     theta_rho = Fr**2 theta
    #
    # and
    #
    #     theta = gamma**2,
    #
    # the corresponding fixed model-buoyancy trace is
    #
    #     C_theta = theta_rho_ref / Fr**2
    #
    # and
    #
    #     C_gamma = sqrt(C_theta).
    # -------------------------------------------------------------

    p.gamma[:, :, 0] = (
        thermal_initial_condition()
    )


    # -------------------------------------------------------------
    # Initial layer-thickness validation.
    # -------------------------------------------------------------

    D0 = (
        p.D_ref
        + p.xi[:, :, 0]
    )

    if (
        not np.all(
            np.isfinite(D0)
        )
        or np.any(D0 <= 0.0)
    ):
        raise ValueError(
            "initial condition produces "
            "non-positive layer thickness"
        )


    # -------------------------------------------------------------
    # Fixed thermal-trace consistency.
    # -------------------------------------------------------------

    if not np.isclose(
        p.C_gamma**2,
        p.C_theta,
        rtol=0.0,
        atol=1.0e-14,
    ):
        raise ValueError(
            "fixed gamma and theta traces "
            "are inconsistent"
        )


    # -------------------------------------------------------------
    # Initial-condition summary.
    # -------------------------------------------------------------

    print(
        "Solid-wall TRSW initial "
        "conditions created."
    )

    print(
        "Initial D range:",
        float(D0.min()),
        float(D0.max()),
    )

    print(
        "Initial gamma range:",
        float(
            p.gamma[:, :, 0].min()
        ),
        float(
            p.gamma[:, :, 0].max()
        ),
    )

    print(
        "Fixed boundary traces: "
        "C_theta=",
        float(p.C_theta),
        "C_gamma=",
        float(p.C_gamma),
    )
    