"""
Implementation-dependent solver and RK4 tests for the bounded
solid-wall TRSW implementation.

These tests are separate from the frozen independent pre-implementation
benchmark.

They verify implementation contracts that depend on the actual solver:

    - exact zero wall-normal momentum tendencies,
    - exact impermeability after RK4,
    - conservative thickness tendency,
    - no mutation or projection of cell-centred gamma,
    - admissible short-step behaviour.

The independent pre-implementation benchmark must remain unchanged.
"""

import numpy as np

import parameters as p

from trsw_rk4 import (
    solve,
    rk4,
)


# =====================================================================
# RHS boundary constraints, mass conservation, and gamma preservation
# =====================================================================


def test_rhs_stage_boundaries_mass_and_no_gamma_projection(
    monkeypatch,
):
    """
    Verify the principal solid-wall RHS contracts.

    The test checks that

        1. west/east u tendencies are exactly zero,

        2. south/north v tendencies are exactly zero,

        3. the conservative thickness tendency has zero domain integral,

        4. solve() does not modify or project the supplied gamma field.

    The input velocity deliberately contains nonzero wall-normal values.
    solve() must internally enforce impermeability before evaluating the
    RHS.
    """

    nx = 8
    ny = 7

    dx = 0.2
    dy = 0.25


    # -----------------------------------------------------------------
    # Temporarily replace grid parameters.
    # -----------------------------------------------------------------

    monkeypatch.setattr(
        p,
        "nx",
        nx,
    )

    monkeypatch.setattr(
        p,
        "ny",
        ny,
    )

    monkeypatch.setattr(
        p,
        "dx",
        dx,
    )

    monkeypatch.setattr(
        p,
        "dy",
        dy,
    )


    # -----------------------------------------------------------------
    # Deliberately non-impermeable input velocity.
    #
    # solve() must constrain the wall-normal values internally.
    # -----------------------------------------------------------------

    u = np.ones(
        (
            nx + 1,
            ny,
        ),
        dtype=float,
    )

    v = np.ones(
        (
            nx,
            ny + 1,
        ),
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Positive thickness.
    # -----------------------------------------------------------------

    xi = np.zeros(
        (
            nx,
            ny,
        ),
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Nonuniform gamma.
    #
    # This is intentionally not equal to the geometric trace at the
    # boundary-adjacent scalar centres.
    #
    # The solver must not project it.
    # -----------------------------------------------------------------

    gamma = (
        np.full(
            (
                nx,
                ny,
            ),
            p.C_gamma,
            dtype=float,
        )
        + 0.01
        * np.arange(
            nx,
            dtype=float,
        )[
            :,
            None,
        ]
    )

    gamma_before = (
        gamma.copy()
    )


    # -----------------------------------------------------------------
    # Evaluate RHS.
    # -----------------------------------------------------------------

    (
        du_dt,
        dv_dt,
        dxi_dt,
        dgamma_dt,
    ) = (
        solve(
            u,
            v,
            xi,
            gamma,
        )
    )


    # -----------------------------------------------------------------
    # Exact zero west/east u tendencies.
    # -----------------------------------------------------------------

    assert np.array_equal(
        du_dt[
            0,
            :,
        ],
        np.zeros(
            ny,
            dtype=float,
        ),
    )

    assert np.array_equal(
        du_dt[
            -1,
            :,
        ],
        np.zeros(
            ny,
            dtype=float,
        ),
    )


    # -----------------------------------------------------------------
    # Exact zero south/north v tendencies.
    # -----------------------------------------------------------------

    assert np.array_equal(
        dv_dt[
            :,
            0,
        ],
        np.zeros(
            nx,
            dtype=float,
        ),
    )

    assert np.array_equal(
        dv_dt[
            :,
            -1,
        ],
        np.zeros(
            nx,
            dtype=float,
        ),
    )


    # -----------------------------------------------------------------
    # Conservative thickness tendency.
    #
    # With exact zero wall-normal mass flux, the domain-integrated
    # thickness tendency must telescope to zero.
    # -----------------------------------------------------------------

    integrated_thickness_tendency = (
        np.sum(
            dxi_dt
        )
        * dx
        * dy
    )

    assert abs(
        integrated_thickness_tendency
    ) < 1.0e-12


    # -----------------------------------------------------------------
    # solve() must not mutate or project gamma.
    # -----------------------------------------------------------------

    assert np.array_equal(
        gamma,
        gamma_before,
    )


    # -----------------------------------------------------------------
    # All returned tendencies must be finite.
    # -----------------------------------------------------------------

    assert np.all(
        np.isfinite(
            du_dt
        )
    )

    assert np.all(
        np.isfinite(
            dv_dt
        )
    )

    assert np.all(
        np.isfinite(
            dxi_dt
        )
    )

    assert np.all(
        np.isfinite(
            dgamma_dt
        )
    )


# =====================================================================
# Short RK4 step
# =====================================================================


def test_short_rk_step_exact_walls(
    monkeypatch,
):
    """
    Verify exact impermeability after one complete RK4 step.

    A resting constant state is used so that the test isolates the RK4
    boundary contract.
    """

    nx = 8
    ny = 7
    nt = 2


    # -----------------------------------------------------------------
    # Temporary model dimensions.
    # -----------------------------------------------------------------

    monkeypatch.setattr(
        p,
        "nx",
        nx,
    )

    monkeypatch.setattr(
        p,
        "ny",
        ny,
    )

    monkeypatch.setattr(
        p,
        "nt",
        nt,
    )


    # -----------------------------------------------------------------
    # Temporary prognostic histories.
    # -----------------------------------------------------------------

    u_history = np.zeros(
        (
            nx + 1,
            ny,
            nt,
        ),
        dtype=float,
    )

    v_history = np.zeros(
        (
            nx,
            ny + 1,
            nt,
        ),
        dtype=float,
    )

    xi_history = np.zeros(
        (
            nx,
            ny,
            nt,
        ),
        dtype=float,
    )

    gamma_history = np.full(
        (
            nx,
            ny,
            nt,
        ),
        p.C_gamma,
        dtype=float,
    )

    monkeypatch.setattr(
        p,
        "u",
        u_history,
    )

    monkeypatch.setattr(
        p,
        "v",
        v_history,
    )

    monkeypatch.setattr(
        p,
        "xi",
        xi_history,
    )

    monkeypatch.setattr(
        p,
        "gamma",
        gamma_history,
    )


    # -----------------------------------------------------------------
    # Advance one RK4 step.
    # -----------------------------------------------------------------

    rk4(
        0
    )


    # -----------------------------------------------------------------
    # Exact west/east impermeability.
    # -----------------------------------------------------------------

    assert np.array_equal(
        p.u[
            0,
            :,
            1,
        ],
        np.zeros(
            ny,
            dtype=float,
        ),
    )

    assert np.array_equal(
        p.u[
            -1,
            :,
            1,
        ],
        np.zeros(
            ny,
            dtype=float,
        ),
    )


    # -----------------------------------------------------------------
    # Exact south/north impermeability.
    # -----------------------------------------------------------------

    assert np.array_equal(
        p.v[
            :,
            0,
            1,
        ],
        np.zeros(
            nx,
            dtype=float,
        ),
    )

    assert np.array_equal(
        p.v[
            :,
            -1,
            1,
        ],
        np.zeros(
            nx,
            dtype=float,
        ),
    )


    # -----------------------------------------------------------------
    # Completed state must remain finite and admissible.
    # -----------------------------------------------------------------

    D = (
        p.D_ref
        + p.xi[
            :,
            :,
            1,
        ]
    )

    assert np.all(
        np.isfinite(
            D
        )
    )

    assert np.all(
        D > 0.0
    )

    assert np.all(
        np.isfinite(
            p.gamma[
                :,
                :,
                1,
            ]
        )
    )

    assert np.all(
        p.gamma[
            :,
            :,
            1,
        ]
        >= 0.0
    )

