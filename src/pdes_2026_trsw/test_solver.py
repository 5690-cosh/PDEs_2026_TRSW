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
# Rolling-state RK4 and frozen time/storage contracts
# =====================================================================


def test_rk4_explicit_state_exact_walls_and_no_history_mutation(monkeypatch):
    """RK4 advances an explicit state and does not own retained history."""
    nx, ny = 8, 7
    monkeypatch.setattr(p, "nx", nx)
    monkeypatch.setattr(p, "ny", ny)

    u = np.zeros((nx + 1, ny), dtype=float)
    v = np.zeros((nx, ny + 1), dtype=float)
    xi = np.zeros((nx, ny), dtype=float)
    gamma = np.full((nx, ny), p.C_gamma, dtype=float)
    inputs_before = tuple(a.copy() for a in (u, v, xi, gamma))

    # Sentinel histories: rk4 must neither read from nor write to them.
    monkeypatch.setattr(p, "u", np.full((nx + 1, ny, 3), 11.0))
    monkeypatch.setattr(p, "v", np.full((nx, ny + 1, 3), 12.0))
    monkeypatch.setattr(p, "xi", np.full((nx, ny, 3), 13.0))
    monkeypatch.setattr(p, "gamma", np.full((nx, ny, 3), 14.0))
    histories_before = tuple(a.copy() for a in (p.u, p.v, p.xi, p.gamma))

    out = rk4(u, v, xi, gamma, dt=p.dt, step=0)
    u_next, v_next, xi_next, gamma_next = out

    assert [a.shape for a in out] == [u.shape, v.shape, xi.shape, gamma.shape]
    for actual, before in zip((u, v, xi, gamma), inputs_before):
        assert np.array_equal(actual, before)
    for actual, before in zip((p.u, p.v, p.xi, p.gamma), histories_before):
        assert np.array_equal(actual, before)

    assert np.array_equal(u_next[0, :], np.zeros(ny))
    assert np.array_equal(u_next[-1, :], np.zeros(ny))
    assert np.array_equal(v_next[:, 0], np.zeros(nx))
    assert np.array_equal(v_next[:, -1], np.zeros(nx))
    assert np.all(np.isfinite(u_next))
    assert np.all(np.isfinite(v_next))
    assert np.all(np.isfinite(xi_next))
    assert np.all(np.isfinite(gamma_next))
    assert np.all(p.D_ref + xi_next > 0.0)
    assert np.all(gamma_next >= 0.0)


def test_rk4_uniform_rest_state_is_stationary(monkeypatch):
    """Uniform warm fluid at rest remains unchanged for one RK4 step."""
    nx, ny = 8, 7
    monkeypatch.setattr(p, "nx", nx)
    monkeypatch.setattr(p, "ny", ny)
    u = np.zeros((nx + 1, ny), dtype=float)
    v = np.zeros((nx, ny + 1), dtype=float)
    xi = np.zeros((nx, ny), dtype=float)
    gamma = np.full((nx, ny), p.C_gamma, dtype=float)
    out = rk4(u, v, xi, gamma, dt=p.dt, step=0)
    for actual, expected in zip(out, (u, v, xi, gamma)):
        assert np.array_equal(actual, expected)


def test_frozen_time_storage_contract():
    """Frozen baseline is 4000 advances and 401 retained states."""
    assert np.isclose(p.dt, 0.0025, rtol=0.0, atol=0.0)
    assert np.isclose(p.t_end, 10.0, rtol=0.0, atol=0.0)
    assert p.n_steps == 4000
    assert p.save_every == 10
    assert p.n_saved_records == 401
    assert p.nt == p.n_saved_records
    assert np.isclose(p.dt_save, 0.025, rtol=0.0, atol=0.0)
    expected_steps = np.arange(0, 4001, 10, dtype=int)
    assert np.array_equal(p.saved_step_indices, expected_steps)
    assert np.array_equal(p.t, p.dt * expected_steps.astype(float))
    assert p.saved_step_indices[-1] == p.n_steps
    assert p.t[-1] == p.t_end
    assert p.u.shape == (p.nx + 1, p.ny, 401)
    assert p.v.shape == (p.nx, p.ny + 1, 401)
    assert p.xi.shape == (p.nx, p.ny, 401)
    assert p.gamma.shape == (p.nx, p.ny, 401)


def test_main_rolling_integration_and_retention_contract():
    """Driver must separate every RK4 advance from retained-state cadence."""
    from pathlib import Path
    source = Path(__file__).with_name("main.py").read_text()
    assert "for step in range(p.n_steps):" in source
    assert "*current_state, dt=p.dt, step=step" in source
    assert "completed_step % p.save_every == 0" in source
    assert "saved_record += 1" in source
    assert "for ts in range(" not in source
    assert "rk4(\n            ts" not in source

