"""
Implementation-dependent diagnostic tests for the bounded solid-wall
TRSW implementation.

These tests exercise the public diagnostic API against exact identities
and simple manufactured states.

They are separate from the frozen independent pre-implementation
benchmark, which must remain unchanged.
"""

import numpy as np

import diagnostics as dg


# =====================================================================
# Thermodynamic identities and resting-state diagnostics
# =====================================================================


def test_thermodynamics_and_resting_state():
    """
    Verify the thermodynamic definitions and a simple resting state.

    For

        gamma = 1

    the diagnostic identities are

        theta = gamma**2

        theta_rho = Fr**2 * theta.

    With

        u = 0
        v = 0
        xi = 0
        D_ref = 1
        f0 = 1
        epsilon = 0.1

    the expected dynamical diagnostics are

        zeta = 0

        total_vorticity = 1

        q = 1.
    """

    nx = 7
    ny = 6


    # -----------------------------------------------------------------
    # Constant thermal field.
    # -----------------------------------------------------------------

    gamma = np.ones(
        (
            nx,
            ny,
        ),
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Resting bounded velocity field.
    # -----------------------------------------------------------------

    u = np.zeros(
        (
            nx + 1,
            ny,
        ),
        dtype=float,
    )

    v = np.zeros(
        (
            nx,
            ny + 1,
        ),
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Zero free-surface displacement.
    # -----------------------------------------------------------------

    xi = np.zeros(
        (
            nx,
            ny,
        ),
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Diagnose the state.
    # -----------------------------------------------------------------

    diagnostics = (
        dg.instantaneous_diagnostics(
            u,
            v,
            xi,
            gamma,
            dx=0.2,
            dy=0.3,
        )
    )


    # -----------------------------------------------------------------
    # theta = gamma**2.
    # -----------------------------------------------------------------

    assert np.allclose(
        diagnostics[
            "theta"
        ],
        gamma**2,
    )


    # -----------------------------------------------------------------
    # With the baseline Fr = 0.1,
    #
    # theta_rho = 0.01 * theta.
    # -----------------------------------------------------------------

    assert np.allclose(
        diagnostics[
            "theta_rho"
        ],
        0.01
        * diagnostics[
            "theta"
        ],
    )


    # -----------------------------------------------------------------
    # Resting relative vorticity.
    # -----------------------------------------------------------------

    assert np.allclose(
        diagnostics[
            "relative_vorticity"
        ],
        0.0,
    )


    # -----------------------------------------------------------------
    # Total vorticity.
    # -----------------------------------------------------------------

    assert np.allclose(
        diagnostics[
            "total_vorticity"
        ],
        1.0,
    )


    # -----------------------------------------------------------------
    # D = 1, so q = 1.
    # -----------------------------------------------------------------

    assert np.allclose(
        diagnostics[
            "potential_vorticity"
        ],
        1.0,
    )


# =====================================================================
# Saved-time derivative
# =====================================================================


def test_temporal_derivative_quadratic():
    """
    Verify the second-order saved-time derivative using

        q(t) = t**2.

    The exact derivative is

        dq/dt = 2 t.

    The implemented centred and one-sided second-order formulas are
    exact for this quadratic polynomial.
    """

    dt = 0.1

    time = (
        dt
        * np.arange(
            5,
            dtype=float,
        )
    )


    # -----------------------------------------------------------------
    # Give q two spatial dimensions so the test also verifies that only
    # the first axis is differentiated.
    # -----------------------------------------------------------------

    q = (
        time[
            :,
            None,
            None,
        ] ** 2
        * np.ones(
            (
                5,
                2,
                3,
            ),
            dtype=float,
        )
    )


    # -----------------------------------------------------------------
    # Numerical derivative.
    # -----------------------------------------------------------------

    numerical = (
        dg.temporal_derivative(
            q,
            dt,
        )
    )


    # -----------------------------------------------------------------
    # Exact derivative.
    # -----------------------------------------------------------------

    exact = (
        2.0
        * time[
            :,
            None,
            None,
        ]
        * np.ones(
            (
                5,
                2,
                3,
            ),
            dtype=float,
        )
    )

    assert np.allclose(
        numerical,
        exact,
    )


# =====================================================================
# Material PV tendency
# =====================================================================


def test_manufactured_material_tendency():
    """
    Verify the material-PV-tendency diagnostic for zero velocity.

    When

        u = 0
        v = 0,

    the advective contribution vanishes exactly and therefore

        Dq/Dt = q_t.
    """

    nx = 7
    ny = 6


    # -----------------------------------------------------------------
    # Arbitrary nonuniform q.
    # -----------------------------------------------------------------

    q = (
        np.arange(
            nx
            * ny,
            dtype=float,
        )
        .reshape(
            nx,
            ny,
        )
    )


    # -----------------------------------------------------------------
    # Constant prescribed temporal tendency.
    # -----------------------------------------------------------------

    q_t = np.full(
        (
            nx,
            ny,
        ),
        2.0,
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Zero bounded velocity.
    # -----------------------------------------------------------------

    u = np.zeros(
        (
            nx + 1,
            ny,
        ),
        dtype=float,
    )

    v = np.zeros(
        (
            nx,
            ny + 1,
        ),
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Diagnosed material tendency.
    # -----------------------------------------------------------------

    tendency = (
        dg.material_pv_tendency(
            q_t,
            q,
            u,
            v,
            dx=1.0,
            dy=1.0,
        )
    )

    assert np.allclose(
        tendency,
        2.0,
    )

