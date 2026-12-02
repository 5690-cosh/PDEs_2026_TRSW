"""Wall-compatible initial state for the bounded solid-wall TRSW model."""

import numpy as np

import parameters as p
from solid_wall_operators import enforce_impermeability


def initial_theta_rho():
    """
    Construct the prescribed physical relative-density contrast.

    The field is

        theta_rho =
            theta_rho_ref
            + theta_rho_amplitude
              * sin(pi * (x - xmin) / Lx)
              * sin(pi * (y - ymin) / Ly)

    The sine factors vanish on every geometric wall, so the connected
    boundary trace is exactly theta_rho_ref while nonzero normal
    gradients remain permitted.
    """

    theta_rho = (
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

    return theta_rho


def thermal_initial_condition():
    """
    Construct the prognostic thermal field gamma directly from theta_rho.

    The authoritative conversion is

        theta = theta_rho / Fr**2

    and

        gamma = sqrt(theta)
              = sqrt(theta_rho) / Fr.

    No thermal_input_mode interface is used.
    """

    theta_rho = initial_theta_rho()

    if not np.all(
        np.isfinite(
            theta_rho
        )
    ):
        raise ValueError(
            "Initial theta_rho contains non-finite values."
        )

    if np.any(
        theta_rho <= 0.0
    ):
        raise ValueError(
            "Initial theta_rho must be strictly positive."
        )

    if np.any(
        theta_rho >= 1.0
    ):
        raise ValueError(
            "Initial theta_rho must satisfy theta_rho < 1."
        )

    gamma0 = (
        np.sqrt(
            theta_rho
        )
        / p.Fr
    )

    if not np.all(
        np.isfinite(
            gamma0
        )
    ):
        raise ValueError(
            "Initial gamma contains non-finite values."
        )

    if np.any(
        gamma0 < 0.0
    ):
        raise ValueError(
            "Initial gamma must be non-negative."
        )

    return gamma0


def init():
    """
    Initialize the bounded solid-wall TRSW prognostic state.

    Initial conditions
    ------------------
    Velocity:
        u = 0
        v = 0

    Free-surface displacement:
        Gaussian perturbation.

    Thermal field:
        Wall-compatible sine-product theta_rho field converted directly
        to gamma.

    The wall-normal velocity values are explicitly constrained to zero.

    The cell-centred gamma field is not projected or overwritten to
    enforce the thermal boundary condition. The geometric boundary
    trace is represented separately by parameters.C_gamma.
    """

    # -----------------------------------------------------------------
    # Initial velocity.
    # -----------------------------------------------------------------

    p.u[:, :, 0] = 0.0
    p.v[:, :, 0] = 0.0

    (
        p.u[:, :, 0],
        p.v[:, :, 0],
    ) = enforce_impermeability(
        p.u[:, :, 0],
        p.v[:, :, 0],
        copy=False,
    )


    # -----------------------------------------------------------------
    # Initial Gaussian free-surface displacement.
    # -----------------------------------------------------------------

    radius_squared = (
        p.xx**2
        + p.yy**2
    )

    p.xi[:, :, 0] = (
        p.xi_amplitude
        * np.exp(
            -radius_squared
            / p.xi_sigma**2
        )
    )


    # -----------------------------------------------------------------
    # Initial thermal field.
    # -----------------------------------------------------------------

    p.gamma[:, :, 0] = (
        thermal_initial_condition()
    )


    # -----------------------------------------------------------------
    # Derived initial fields used for admissibility checks.
    # -----------------------------------------------------------------

    D0 = (
        p.D_ref
        + p.xi[:, :, 0]
    )

    theta_rho0 = (
        p.Fr
        * p.gamma[:, :, 0]
    ) ** 2


    # -----------------------------------------------------------------
    # Thickness admissibility.
    # -----------------------------------------------------------------

    if not np.all(
        np.isfinite(
            D0
        )
    ):
        raise ValueError(
            "Initial total thickness contains non-finite values."
        )

    if np.any(
        D0 <= 0.0
    ):
        raise ValueError(
            "Initial total thickness D must be strictly positive."
        )


    # -----------------------------------------------------------------
    # Thermal admissibility.
    # -----------------------------------------------------------------

    if not np.all(
        np.isfinite(
            p.gamma[:, :, 0]
        )
    ):
        raise ValueError(
            "Initial gamma contains non-finite values."
        )

    if np.any(
        p.gamma[:, :, 0] < 0.0
    ):
        raise ValueError(
            "Initial gamma must be non-negative."
        )

    if not np.all(
        np.isfinite(
            theta_rho0
        )
    ):
        raise ValueError(
            "Initial theta_rho contains non-finite values."
        )

    if np.any(
        theta_rho0 <= 0.0
    ):
        raise ValueError(
            "Initial theta_rho must be strictly positive."
        )

    if np.any(
        theta_rho0 >= 1.0
    ):
        raise ValueError(
            "Initial theta_rho must satisfy theta_rho < 1."
        )


    # -----------------------------------------------------------------
    # Fixed connected thermal-trace consistency.
    #
    # The geometric trace is not stored in the cell-centred gamma
    # array. These checks verify only the parameter relationship.
    # -----------------------------------------------------------------

    if not np.isclose(
        p.C_gamma**2,
        p.C_theta,
        rtol=0.0,
        atol=1.0e-14,
    ):
        raise ValueError(
            "C_gamma and C_theta are inconsistent."
        )

    expected_C_theta = (
        p.theta_rho_ref
        / p.Fr**2
    )

    if not np.isclose(
        p.C_theta,
        expected_C_theta,
        rtol=0.0,
        atol=1.0e-14,
    ):
        raise ValueError(
            "C_theta is inconsistent with theta_rho_ref and Fr."
        )

    expected_C_gamma = (
        np.sqrt(
            p.theta_rho_ref
        )
        / p.Fr
    )

    if not np.isclose(
        p.C_gamma,
        expected_C_gamma,
        rtol=0.0,
        atol=1.0e-14,
    ):
        raise ValueError(
            "C_gamma is inconsistent with theta_rho_ref and Fr."
        )


    # -----------------------------------------------------------------
    # Exact impermeability check.
    # -----------------------------------------------------------------

    if not np.array_equal(
        p.u[0, :, 0],
        np.zeros(
            p.ny,
            dtype=float,
        ),
    ):
        raise ValueError(
            "West-wall u velocity is not exactly zero."
        )

    if not np.array_equal(
        p.u[-1, :, 0],
        np.zeros(
            p.ny,
            dtype=float,
        ),
    ):
        raise ValueError(
            "East-wall u velocity is not exactly zero."
        )

    if not np.array_equal(
        p.v[:, 0, 0],
        np.zeros(
            p.nx,
            dtype=float,
        ),
    ):
        raise ValueError(
            "South-wall v velocity is not exactly zero."
        )

    if not np.array_equal(
        p.v[:, -1, 0],
        np.zeros(
            p.nx,
            dtype=float,
        ),
    ):
        raise ValueError(
            "North-wall v velocity is not exactly zero."
        )


    print(
        "Solid-wall initial conditions created."
    )

