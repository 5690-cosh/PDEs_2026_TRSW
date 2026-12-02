"""Bounded diagnostic, RK-stage, and NetCDF regression tests.

These tests exercise the solid-wall TRSW diagnostic definitions,
bounded C-grid shapes, exact wall-normal velocity constraints,
conservative thickness tendency, temporal PV differentiation,
and NetCDF schema/formula consistency.

Expensive full-model grid/time convergence tests are intentionally
reserved for Phase B and are not part of this default unit-test suite.
"""

import numpy as np
import pytest

import parameters as p
import diagnostics as dg

from trsw_rk4 import solve


def test_thermodynamic_scaling_and_fixed_trace():
    """Check theta, theta_rho, rho, and the fixed thermal trace."""

    gamma = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ],
        dtype=np.float64,
    )

    theta, theta_rho, rho = (
        dg.thermodynamic_fields(
            gamma,
            Fr=0.1,
            rho_ref=1000.0,
        )
    )

    assert np.array_equal(
        theta,
        gamma**2,
    )

    assert np.allclose(
        theta_rho,
        0.01 * theta,
    )

    assert np.allclose(
        rho,
        1000.0
        * (
            1.0
            - theta_rho
        ),
    )

    assert p.C_theta == pytest.approx(
        p.theta_rho_ref
        / p.Fr**2
    )

    assert p.C_gamma**2 == pytest.approx(
        p.C_theta
    )


def test_stage_rhs_enforces_exact_wall_tendencies():
    """Check exact impermeability in one RHS evaluation."""

    rng = np.random.default_rng(
        1
    )

    u = rng.normal(
        size=(
            p.nx + 1,
            p.ny,
        )
    )

    v = rng.normal(
        size=(
            p.nx,
            p.ny + 1,
        )
    )

    xi = np.zeros(
        (
            p.nx,
            p.ny,
        ),
        dtype=np.float64,
    )

    gamma = np.full_like(
        xi,
        p.C_gamma,
    )

    (
        du_dt,
        dv_dt,
        dxi_dt,
        dgamma_dt,
    ) = solve(
        u,
        v,
        xi,
        gamma,
    )

    # -------------------------------------------------------------
    # West/east normal velocity tendencies must be exactly zero.
    # -------------------------------------------------------------

    assert np.array_equal(
        du_dt[
            [0, -1],
            :,
        ],
        np.zeros_like(
            du_dt[
                [0, -1],
                :,
            ]
        ),
    )

    # -------------------------------------------------------------
    # South/north normal velocity tendencies must be exactly zero.
    # -------------------------------------------------------------

    assert np.array_equal(
        dv_dt[
            :,
            [0, -1],
        ],
        np.zeros_like(
            dv_dt[
                :,
                [0, -1],
            ]
        ),
    )

    # -------------------------------------------------------------
    # Conservative closed-basin thickness tendency.
    #
    # The domain integral of xi_t should vanish because the normal
    # thickness flux is zero on every physical wall.
    # -------------------------------------------------------------

    assert abs(
        np.sum(
            dxi_dt
        )
        * p.dx
        * p.dy
    ) < 5.0e-13

    # -------------------------------------------------------------
    # All returned tendencies must have the expected shapes.
    # -------------------------------------------------------------

    assert du_dt.shape == (
        p.nx + 1,
        p.ny,
    )

    assert dv_dt.shape == (
        p.nx,
        p.ny + 1,
    )

    assert dxi_dt.shape == (
        p.nx,
        p.ny,
    )

    assert dgamma_dt.shape == (
        p.nx,
        p.ny,
    )


def test_instantaneous_formulas():
    """Check the basic diagnostic formulas for a resting uniform state."""

    nx = 8
    ny = 7

    u = np.zeros(
        (
            nx + 1,
            ny,
        ),
        dtype=np.float64,
    )

    v = np.zeros(
        (
            nx,
            ny + 1,
        ),
        dtype=np.float64,
    )

    xi = np.zeros(
        (
            nx,
            ny,
        ),
        dtype=np.float64,
    )

    gamma = np.full(
        (
            nx,
            ny,
        ),
        p.C_gamma,
        dtype=np.float64,
    )

    result = (
        dg.instantaneous_diagnostics(
            u,
            v,
            xi,
            gamma,
            dx=0.2,
            dy=0.3,
        )
    )

    # theta = gamma^2.
    assert np.allclose(
        result[
            "theta"
        ],
        gamma**2,
    )

    # Resting flow has zero relative vorticity.
    assert np.allclose(
        result[
            "relative_vorticity"
        ],
        0.0,
    )

    # Total vorticity is f0 + epsilon*zeta.
    assert np.allclose(
        result[
            "total_vorticity"
        ],
        p.f0,
    )

    # Uniform D = D_ref.
    assert np.allclose(
        result[
            "D"
        ],
        p.D_ref,
    )

    # q = f0 / D_ref for the resting uniform state.
    assert np.allclose(
        result[
            "potential_vorticity"
        ],
        p.f0
        / p.D_ref,
    )

    # Uniform D and theta give zero Jacobian and zero PV source.
    assert np.allclose(
        result[
            "signed_jacobian"
        ],
        0.0,
    )

    assert np.allclose(
        result[
            "pv_source"
        ],
        0.0,
    )


def test_temporal_derivative_endpoints_exact_for_quadratic():
    """The second-order time derivative should differentiate t^2 exactly."""

    dt = 0.1

    time = (
        dt
        * np.arange(
            5,
            dtype=np.float64,
        )
    )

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
            dtype=np.float64,
        )
    )

    q_t = dg.temporal_derivative(
        q,
        dt,
    )

    exact = (
        2.0
        * time[
            :,
            None,
            None,
        ]
    )

    assert np.allclose(
        q_t,
        exact,
    )


def test_material_pv_tendency_manufactured_source():
    """With zero velocity, the material PV tendency must equal q_t."""

    nx = 7
    ny = 6

    q = np.arange(
        nx * ny,
        dtype=np.float64,
    ).reshape(
        nx,
        ny,
    )

    q_t = np.full(
        (
            nx,
            ny,
        ),
        2.0,
        dtype=np.float64,
    )

    u = np.zeros(
        (
            nx + 1,
            ny,
        ),
        dtype=np.float64,
    )

    v = np.zeros(
        (
            nx,
            ny + 1,
        ),
        dtype=np.float64,
    )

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


def test_netcdf_roundtrip_short(
    monkeypatch,
    tmp_path,
):
    """Check bounded-grid NetCDF dimensions and diagnostic formulas."""

    pytest.importorskip(
        "netCDF4"
    )

    from netCDF4 import Dataset

    from saver import (
        data_saver,
        SPATIAL_DIAGNOSTICS,
        SCALAR_DIAGNOSTICS,
    )

    # -------------------------------------------------------------
    # Small synthetic bounded grid.
    # -------------------------------------------------------------

    nx = 6
    ny = 5
    nt = 3

    dx = 0.2
    dy = 0.3
    dt = 0.01

    x = (
        np.arange(
            nx,
            dtype=np.float64,
        )
        + 0.5
    ) * dx

    y = (
        np.arange(
            ny,
            dtype=np.float64,
        )
        + 0.5
    ) * dy

    xu = (
        np.arange(
            nx + 1,
            dtype=np.float64,
        )
        * dx
    )

    yv = (
        np.arange(
            ny + 1,
            dtype=np.float64,
        )
        * dy
    )

    time = (
        dt
        * np.arange(
            nt,
            dtype=np.float64,
        )
    )

    # -------------------------------------------------------------
    # Temporarily replace the global parameter-grid dimensions.
    # -------------------------------------------------------------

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

    monkeypatch.setattr(
        p,
        "x",
        x,
    )

    monkeypatch.setattr(
        p,
        "y",
        y,
    )

    monkeypatch.setattr(
        p,
        "xu",
        xu,
    )

    monkeypatch.setattr(
        p,
        "yv",
        yv,
    )

    monkeypatch.setattr(
        p,
        "t",
        time,
    )

    # -------------------------------------------------------------
    # Resting uniform synthetic history.
    # -------------------------------------------------------------

    u = np.zeros(
        (
            nx + 1,
            ny,
            nt,
        ),
        dtype=np.float64,
    )

    v = np.zeros(
        (
            nx,
            ny + 1,
            nt,
        ),
        dtype=np.float64,
    )

    xi = np.zeros(
        (
            nx,
            ny,
            nt,
        ),
        dtype=np.float64,
    )

    gamma = np.full(
        (
            nx,
            ny,
            nt,
        ),
        p.C_gamma,
        dtype=np.float64,
    )

    monkeypatch.setattr(
        p,
        "u",
        u,
    )

    monkeypatch.setattr(
        p,
        "v",
        v,
    )

    monkeypatch.setattr(
        p,
        "xi",
        xi,
    )

    monkeypatch.setattr(
        p,
        "gamma",
        gamma,
    )

    # -------------------------------------------------------------
    # Save the synthetic history.
    # -------------------------------------------------------------

    output_file = (
        tmp_path
        / "solid_wall_test.nc"
    )

    data_saver(
        output_file
    )

    # -------------------------------------------------------------
    # Re-open and verify the schema and formulas.
    # -------------------------------------------------------------

    with Dataset(
        output_file
    ) as nc:

        # ---------------------------------------------------------
        # Staggered prognostic dimensions.
        # ---------------------------------------------------------

        assert nc[
            "u"
        ].dimensions == (
            "time",
            "y",
            "x_u",
        )

        assert nc[
            "v"
        ].dimensions == (
            "time",
            "y_v",
            "x",
        )

        assert nc[
            "xi"
        ].dimensions == (
            "time",
            "y",
            "x",
        )

        assert nc[
            "gamma"
        ].dimensions == (
            "time",
            "y",
            "x",
        )

        # ---------------------------------------------------------
        # Scalar-centred diagnostic dimensions.
        # ---------------------------------------------------------

        for name in SPATIAL_DIAGNOSTICS:

            assert nc[
                name
            ].dimensions == (
                "time",
                "y",
                "x",
            )

        # ---------------------------------------------------------
        # Scalar time-series dimensions.
        # ---------------------------------------------------------

        for name in SCALAR_DIAGNOSTICS:

            assert nc[
                name
            ].dimensions == (
                "time",
            )

        # ---------------------------------------------------------
        # theta = gamma^2.
        # ---------------------------------------------------------

        assert np.allclose(
            nc[
                "theta"
            ][:],
            nc[
                "gamma"
            ][:] ** 2,
        )

        # ---------------------------------------------------------
        # theta_rho = Fr^2 theta.
        # ---------------------------------------------------------

        assert np.allclose(
            nc[
                "theta_rho"
            ][:],
            p.Fr**2
            * nc[
                "theta"
            ][:],
        )

        # ---------------------------------------------------------
        # rho = rho_ref (1 - theta_rho).
        # ---------------------------------------------------------

        assert np.allclose(
            nc[
                "rho"
            ][:],
            p.rho_ref
            * (
                1.0
                - nc[
                    "theta_rho"
                ][:]
            ),
        )

        # ---------------------------------------------------------
        # Total vorticity must retain epsilon weighting.
        #
        #     omega_a = f0 + epsilon*zeta.
        # ---------------------------------------------------------

        assert np.allclose(
            nc[
                "total_vorticity"
            ][:],
            p.f0
            + p.epsilon
            * nc[
                "relative_vorticity"
            ][:],
        )

        # ---------------------------------------------------------
        # q = total_vorticity / D.
        # ---------------------------------------------------------

        assert np.allclose(
            nc[
                "potential_vorticity"
            ][:],
            nc[
                "total_vorticity"
            ][:]
            / nc[
                "D"
            ][:],
        )

        # ---------------------------------------------------------
        # S_q = J(D,theta)/(2D).
        #
        # No Fr^-2 or epsilon^-1 factor is permitted.
        # ---------------------------------------------------------

        assert np.allclose(
            nc[
                "pv_source"
            ][:],
            nc[
                "signed_jacobian"
            ][:]
            / (
                2.0
                * nc[
                    "D"
                ][:]
            ),
        )

        # ---------------------------------------------------------
        # Resting uniform state:
        #
        #     zeta = 0,
        #     J = 0,
        #     S_q = 0,
        #     Dq/Dt = 0,
        #     residual = 0.
        # ---------------------------------------------------------

        assert np.allclose(
            nc[
                "relative_vorticity"
            ][:],
            0.0,
        )

        assert np.allclose(
            nc[
                "signed_jacobian"
            ][:],
            0.0,
        )

        assert np.allclose(
            nc[
                "pv_source"
            ][:],
            0.0,
        )

        assert np.allclose(
            nc[
                "material_pv_tendency"
            ][:],
            0.0,
        )

        assert np.allclose(
            nc[
                "pv_budget_residual"
            ][:],
            0.0,
        )


