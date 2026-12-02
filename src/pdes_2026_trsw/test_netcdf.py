"""
Implementation-dependent NetCDF tests for the bounded solid-wall TRSW
implementation.

These tests verify that saver.py preserves the staggered Arakawa C-grid
geometry in the NetCDF schema and that the principal diagnostic
identities survive the write/read round trip.

These tests are separate from the frozen independent pre-implementation
benchmark, which must remain unchanged.
"""

import numpy as np
import pytest

import parameters as p


# =====================================================================
# Staggered NetCDF schema and diagnostic round trip
# =====================================================================


def test_staggered_netcdf_roundtrip(
    monkeypatch,
    tmp_path,
):
    """
    Verify the solid-wall NetCDF output contract.

    The test checks

        u:
            (time, y, x_u)

        v:
            (time, y_v, x)

        scalar diagnostics:
            (time, y, x)

        scalar diagnostic time series:
            (time,)

    It also verifies the saved diagnostic identities

        theta = gamma**2

        total_vorticity =
            f0 + epsilon * relative_vorticity

        q =
            total_vorticity / D

        pv_source =
            signed_jacobian / (2 * D).

    A resting constant state is used, for which the diagnosed PV-budget
    residual should be zero.
    """

    pytest.importorskip(
        "netCDF4"
    )

    from netCDF4 import Dataset

    from saver import (
        data_saver,
        SPATIAL_DIAGNOSTICS,
        SCALAR_DIAGNOSTICS,
    )


    # -----------------------------------------------------------------
    # Small temporary grid.
    # -----------------------------------------------------------------

    nx = 6
    ny = 5
    nt = 3

    dx = 0.2
    dy = 0.3
    dt = 0.01


    # -----------------------------------------------------------------
    # Temporary grid parameters.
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
    # Temporary bounded coordinates.
    # -----------------------------------------------------------------

    x = (
        (
            np.arange(
                nx,
                dtype=float,
            )
            + 0.5
        )
        * dx
    )

    y = (
        (
            np.arange(
                ny,
                dtype=float,
            )
            + 0.5
        )
        * dy
    )

    x_u = (
        np.arange(
            nx + 1,
            dtype=float,
        )
        * dx
    )

    y_v = (
        np.arange(
            ny + 1,
            dtype=float,
        )
        * dy
    )

    time = (
        dt
        * np.arange(
            nt,
            dtype=float,
        )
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
        x_u,
    )

    monkeypatch.setattr(
        p,
        "yv",
        y_v,
    )

    monkeypatch.setattr(
        p,
        "t",
        time,
    )


    # -----------------------------------------------------------------
    # Resting prognostic histories.
    #
    # u and v satisfy exact impermeability.
    #
    # xi = 0 gives D = D_ref.
    #
    # gamma = C_gamma gives a spatially uniform thermal state.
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
    # Temporary output file.
    # -----------------------------------------------------------------

    filename = (
        tmp_path
        / "solid_wall_test.nc"
    )


    # -----------------------------------------------------------------
    # Write the file.
    # -----------------------------------------------------------------

    data_saver(
        filename
    )


    # -----------------------------------------------------------------
    # Reopen and verify the saved schema and identities.
    # -----------------------------------------------------------------

    with Dataset(
        filename,
        "r",
    ) as dataset:


        # =============================================================
        # Dimensions
        # =============================================================

        assert len(
            dataset.dimensions[
                "x"
            ]
        ) == nx

        assert len(
            dataset.dimensions[
                "y"
            ]
        ) == ny

        assert len(
            dataset.dimensions[
                "x_u"
            ]
        ) == (
            nx + 1
        )

        assert len(
            dataset.dimensions[
                "y_v"
            ]
        ) == (
            ny + 1
        )

        assert len(
            dataset.dimensions[
                "time"
            ]
        ) == nt


        # =============================================================
        # Prognostic staggered dimensions
        # =============================================================

        assert (
            dataset.variables[
                "u"
            ].dimensions
            == (
                "time",
                "y",
                "x_u",
            )
        )

        assert (
            dataset.variables[
                "v"
            ].dimensions
            == (
                "time",
                "y_v",
                "x",
            )
        )

        assert (
            dataset.variables[
                "xi"
            ].dimensions
            == (
                "time",
                "y",
                "x",
            )
        )

        assert (
            dataset.variables[
                "gamma"
            ].dimensions
            == (
                "time",
                "y",
                "x",
            )
        )


        # =============================================================
        # Spatial diagnostic dimensions
        # =============================================================

        for name in SPATIAL_DIAGNOSTICS:

            assert (
                dataset.variables[
                    name
                ].dimensions
                == (
                    "time",
                    "y",
                    "x",
                )
            )


        # =============================================================
        # Scalar diagnostic dimensions
        # =============================================================

        for name in SCALAR_DIAGNOSTICS:

            assert (
                dataset.variables[
                    name
                ].dimensions
                == (
                    "time",
                )
            )


        # =============================================================
        # Coordinate round trip
        # =============================================================

        assert np.allclose(
            dataset.variables[
                "x"
            ][:],
            x,
        )

        assert np.allclose(
            dataset.variables[
                "y"
            ][:],
            y,
        )

        assert np.allclose(
            dataset.variables[
                "x_u"
            ][:],
            x_u,
        )

        assert np.allclose(
            dataset.variables[
                "y_v"
            ][:],
            y_v,
        )

        assert np.allclose(
            dataset.variables[
                "time"
            ][:],
            time,
        )


        # =============================================================
        # Prognostic round trip
        # =============================================================

        assert np.allclose(
            dataset.variables[
                "u"
            ][:],
            u_history.transpose(
                2,
                1,
                0,
            ),
        )

        assert np.allclose(
            dataset.variables[
                "v"
            ][:],
            v_history.transpose(
                2,
                1,
                0,
            ),
        )

        assert np.allclose(
            dataset.variables[
                "xi"
            ][:],
            xi_history.transpose(
                2,
                1,
                0,
            ),
        )

        assert np.allclose(
            dataset.variables[
                "gamma"
            ][:],
            gamma_history.transpose(
                2,
                1,
                0,
            ),
        )


        # =============================================================
        # theta = gamma**2
        # =============================================================

        gamma_saved = np.asarray(
            dataset.variables[
                "gamma"
            ][:],
            dtype=float,
        )

        theta_saved = np.asarray(
            dataset.variables[
                "theta"
            ][:],
            dtype=float,
        )

        assert np.allclose(
            theta_saved,
            gamma_saved**2,
        )


        # =============================================================
        # theta_rho = Fr**2 * theta
        # =============================================================

        theta_rho_saved = np.asarray(
            dataset.variables[
                "theta_rho"
            ][:],
            dtype=float,
        )

        assert np.allclose(
            theta_rho_saved,
            p.Fr**2
            * theta_saved,
        )


        # =============================================================
        # D = D_ref + xi
        # =============================================================

        D_saved = np.asarray(
            dataset.variables[
                "D"
            ][:],
            dtype=float,
        )

        xi_saved = np.asarray(
            dataset.variables[
                "xi"
            ][:],
            dtype=float,
        )

        assert np.allclose(
            D_saved,
            p.D_ref
            + xi_saved,
        )


        # =============================================================
        # total_vorticity =
        #
        #     f0 + epsilon * relative_vorticity
        # =============================================================

        relative_vorticity_saved = np.asarray(
            dataset.variables[
                "relative_vorticity"
            ][:],
            dtype=float,
        )

        total_vorticity_saved = np.asarray(
            dataset.variables[
                "total_vorticity"
            ][:],
            dtype=float,
        )

        assert np.allclose(
            total_vorticity_saved,
            p.f0
            + p.epsilon
            * relative_vorticity_saved,
        )


        # =============================================================
        # q = total_vorticity / D
        # =============================================================

        q_saved = np.asarray(
            dataset.variables[
                "potential_vorticity"
            ][:],
            dtype=float,
        )

        assert np.allclose(
            q_saved,
            total_vorticity_saved
            / D_saved,
        )


        # =============================================================
        # pv_source =
        #
        #     J(D, theta) / (2 D)
        # =============================================================

        jacobian_saved = np.asarray(
            dataset.variables[
                "signed_jacobian"
            ][:],
            dtype=float,
        )

        source_saved = np.asarray(
            dataset.variables[
                "pv_source"
            ][:],
            dtype=float,
        )

        assert np.allclose(
            source_saved,
            jacobian_saved
            / (
                2.0
                * D_saved
            ),
        )


        # =============================================================
        # Resting-state PV budget.
        #
        # q is constant in space and time, so
        #
        #     Dq/Dt = 0
        #
        # and
        #
        #     J(D, theta) = 0.
        #
        # Therefore the residual is zero.
        # =============================================================

        material_tendency_saved = np.asarray(
            dataset.variables[
                "material_pv_tendency"
            ][:],
            dtype=float,
        )

        residual_saved = np.asarray(
            dataset.variables[
                "pv_budget_residual"
            ][:],
            dtype=float,
        )

        assert np.allclose(
            material_tendency_saved,
            0.0,
        )

        assert np.allclose(
            source_saved,
            0.0,
        )

        assert np.allclose(
            residual_saved,
            0.0,
        )


        # =============================================================
        # Frozen thermal-trace metadata
        # =============================================================

        assert np.isclose(
            dataset.getncattr(
                "C_theta"
            ),
            p.C_theta,
        )

        assert np.isclose(
            dataset.getncattr(
                "C_gamma"
            ),
            p.C_gamma,
        )

        assert np.isclose(
            dataset.getncattr(
                "C_gamma"
            ) ** 2,
            dataset.getncattr(
                "C_theta"
            ),
        )


        # =============================================================
        # Boundary-treatment metadata
        # =============================================================

        assert (
            dataset.getncattr(
                "spatial_wrapping"
            )
            == "none"
        )

        assert (
            "no projection"
            in dataset.getncattr(
                "thermal_boundary_treatment"
            ).lower()
        )

        assert (
            "constrained"
            in dataset.getncattr(
                "velocity_boundary_treatment"
            ).lower()
        )

