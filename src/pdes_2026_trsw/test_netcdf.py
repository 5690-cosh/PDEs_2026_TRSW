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
        # Frozen signed circulation time series.
        # =============================================================

        circulation_positive_saved = np.asarray(
            dataset.variables["circulation_positive"][:],
            dtype=float,
        )
        circulation_negative_saved = np.asarray(
            dataset.variables["circulation_negative"][:],
            dtype=float,
        )
        circulation_net_saved = np.asarray(
            dataset.variables["circulation_net"][:],
            dtype=float,
        )

        expected_positive = (
            np.maximum(relative_vorticity_saved, 0.0).sum(axis=(1, 2))
            * p.dx * p.dy
        )
        expected_negative = (
            np.minimum(relative_vorticity_saved, 0.0).sum(axis=(1, 2))
            * p.dx * p.dy
        )
        expected_net = expected_positive + expected_negative

        assert np.allclose(circulation_positive_saved, expected_positive)
        assert np.allclose(circulation_negative_saved, expected_negative)
        assert np.allclose(circulation_net_saved, expected_net)
        assert np.all(circulation_positive_saved >= 0.0)
        assert np.all(circulation_negative_saved <= 0.0)
        assert np.allclose(
            circulation_net_saved,
            circulation_positive_saved + circulation_negative_saved,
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


# =====================================================================
# Hardened output behaviour and frozen experiment metadata
# =====================================================================


def _patch_small_saver_state(monkeypatch):
    """Install a three-record resting state suitable for saver tests."""
    nx, ny, nt = 4, 3, 3
    dx, dy, record_dt = 0.2, 0.3, 0.025
    monkeypatch.setattr(p, "nx", nx)
    monkeypatch.setattr(p, "ny", ny)
    monkeypatch.setattr(p, "nt", nt)
    monkeypatch.setattr(p, "n_saved_records", nt)
    monkeypatch.setattr(p, "dx", dx)
    monkeypatch.setattr(p, "dy", dy)
    monkeypatch.setattr(p, "x", (np.arange(nx) + 0.5) * dx)
    monkeypatch.setattr(p, "y", (np.arange(ny) + 0.5) * dy)
    monkeypatch.setattr(p, "xu", np.arange(nx + 1) * dx)
    monkeypatch.setattr(p, "yv", np.arange(ny + 1) * dy)
    monkeypatch.setattr(p, "t", record_dt * np.arange(nt, dtype=float))
    monkeypatch.setattr(p, "u", np.zeros((nx + 1, ny, nt)))
    monkeypatch.setattr(p, "v", np.zeros((nx, ny + 1, nt)))
    monkeypatch.setattr(p, "xi", np.zeros((nx, ny, nt)))
    monkeypatch.setattr(
        p, "gamma", np.full((nx, ny, nt), p.C_gamma, dtype=float)
    )
    return nx, ny, nt


def test_saver_creates_parent_directory_and_refuses_overwrite(monkeypatch, tmp_path):
    pytest.importorskip("netCDF4")
    from saver import data_saver

    _patch_small_saver_state(monkeypatch)
    monkeypatch.setattr(p, "overwrite", False)
    filename = tmp_path / "S0_B0" / "variant" / "run.nc"
    assert not filename.parent.exists()

    data_saver(filename)
    assert filename.is_file()
    assert filename.parent.is_dir()

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        data_saver(filename)


def test_saver_allows_explicit_overwrite(monkeypatch, tmp_path):
    pytest.importorskip("netCDF4")
    from saver import data_saver

    _patch_small_saver_state(monkeypatch)
    filename = tmp_path / "overwrite" / "run.nc"
    filename.parent.mkdir(parents=True)
    filename.write_bytes(b"sentinel")
    monkeypatch.setattr(p, "overwrite", True)

    data_saver(filename)
    assert filename.stat().st_size > len(b"sentinel")


def test_netcdf_contains_complete_frozen_experiment_identity(monkeypatch, tmp_path):
    pytest.importorskip("netCDF4")
    from netCDF4 import Dataset
    from saver import data_saver

    _patch_small_saver_state(monkeypatch)
    monkeypatch.setattr(p, "overwrite", False)
    filename = tmp_path / "metadata" / "run.nc"
    data_saver(filename)

    expected_numeric = {
        "xi_amplitude": p.xi_amplitude,
        "xi_sigma": p.xi_sigma,
        "filament_center_x": p.filament_center_x,
        "filament_center_y": p.filament_center_y,
        "filament_orientation": p.filament_orientation,
        "filament_length": p.filament_length,
        "filament_width": p.filament_width,
        "filament_delta_s": p.filament_delta_s,
        "rho_ref": p.rho_ref,
        "rho_warm": p.rho_warm,
        "rho_cold": p.rho_cold,
        "theta_rho_warm": p.theta_rho_warm,
        "theta_rho_cold": p.theta_rho_cold,
        "delta_theta_rho": p.delta_theta_rho,
        "epsilon": p.epsilon,
        "Fr": p.Fr,
        "f0": p.f0,
        "D_ref": p.D_ref,
        "dt": p.dt,
        "t_end": p.t_end,
        "n_steps": p.n_steps,
        "save_every": p.save_every,
        "dt_save": p.dt_save,
        "tau_tail": p.tau_tail,
        "boundary_tail_max": p.boundary_tail_max,
        "C_theta": p.C_theta,
        "C_gamma": p.C_gamma,
    }

    with Dataset(filename, "r") as ds:
        assert ds.getncattr("case_id") == p.case_id
        assert ds.getncattr("surface_mode") == p.surface_mode
        assert ds.getncattr("buoyancy_mode") == p.buoyancy_mode
        assert ds.getncattr("filament_active") == str(bool(p.filament_active))
        expected_delta = (
            "not_applicable" if p.filament_delta_n is None
            else format(float(p.filament_delta_n), ".17g")
        )
        assert ds.getncattr("filament_delta_n") == expected_delta
        for name, expected in expected_numeric.items():
            assert np.isclose(float(ds.getncattr(name)), float(expected))


def test_frozen_saved_time_coordinate_maps_steps_zero_to_4000():
    """The production coordinate is exactly the frozen save cadence."""
    assert p.n_steps == 4000
    assert p.save_every == 10
    assert p.n_saved_records == 401
    expected_steps = np.arange(0, 4001, 10, dtype=int)
    expected_time = expected_steps.astype(float) * p.dt
    assert np.array_equal(p.saved_step_indices, expected_steps)
    assert np.array_equal(p.t, expected_time)
    assert p.t[0] == 0.0
    assert p.t[-1] == 10.0
    assert np.allclose(np.diff(p.t), 0.025, rtol=0.0, atol=2e-15)
