
"""
Implementation-dependent NetCDF tests for the revised bounded
solid-wall TRSW diagnostics and visualisation output.

These tests verify that saver.py preserves the staggered Arakawa C-grid
schema while adding the new gradient and energy diagnostics.

The tests cover

    - D_x,
    - D_y,
    - |grad D|,
    - theta_x,
    - theta_y,
    - |grad theta|,
    - kinetic energy,
    - thermal/potential energy,
    - total energy,
    - energy decomposition,
    - gradient metadata,
    - energy metadata.

The frozen independent pre-implementation benchmark files must remain
unchanged.
"""

import numpy as np
import pytest

import parameters as p

from saver import (
    data_saver,
    SPATIAL_DIAGNOSTICS,
    SCALAR_DIAGNOSTICS,
)


# =====================================================================
# New NetCDF gradient and energy diagnostics
# =====================================================================


def test_new_netcdf_fields_and_roundtrip(
    monkeypatch,
    tmp_path,
):
    """
    Verify the revised NetCDF output contract.

    The test checks that the new gradient fields are stored as

        (time, y, x)

    and the new energy diagnostics are stored as

        (time,).

    It also verifies

        energy_total
            =
            energy_kinetic
            + energy_thermal.

    A resting constant state is used.

    For this state,

        D = constant

    and

        theta = C_theta,

    so all saved D and theta gradient components must vanish.
    """

    pytest.importorskip(
        "netCDF4"
    )

    from netCDF4 import Dataset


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
    # xi = 0 gives
    #
    #     D = D_ref.
    #
    # gamma = C_gamma gives
    #
    #     theta = C_theta.
    #
    # Therefore both D and theta are spatially constant and all
    # gradient diagnostics should vanish.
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
        / "visualisation_update_test.nc"
    )


    # -----------------------------------------------------------------
    # Write the revised NetCDF file.
    # -----------------------------------------------------------------

    data_saver(
        filename
    )


    # -----------------------------------------------------------------
    # Reopen and verify the schema and identities.
    # -----------------------------------------------------------------

    with Dataset(
        filename,
        "r",
    ) as dataset:


        # =============================================================
        # Existing staggered dimensions remain unchanged.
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
        # Existing prognostic staggering remains unchanged.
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
        # New gradient fields must exist.
        # =============================================================

        gradient_fields = (
            "D_x",
            "D_y",
            "grad_D_magnitude",
            "theta_x",
            "theta_y",
            "grad_theta_magnitude",
        )

        for name in gradient_fields:

            assert (
                name
                in dataset.variables
            )


        # =============================================================
        # New gradient fields must use scalar-centred dimensions.
        # =============================================================

        for name in gradient_fields:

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
        # New energy variables must exist.
        # =============================================================

        energy_fields = (
            "energy_kinetic",
            "energy_thermal",
            "energy_total",
        )

        for name in energy_fields:

            assert (
                name
                in dataset.variables
            )


        # =============================================================
        # Energy variables must be scalar time series.
        # =============================================================

        for name in energy_fields:

            assert (
                dataset.variables[
                    name
                ].dimensions
                == (
                    "time",
                )
            )


        # =============================================================
        # Public diagnostic lists must include the new fields.
        # =============================================================

        for name in gradient_fields:

            assert (
                name
                in SPATIAL_DIAGNOSTICS
            )

        for name in energy_fields:

            assert (
                name
                in SCALAR_DIAGNOSTICS
            )


        # =============================================================
        # Constant D must have zero generic bounded gradient.
        # =============================================================

        D_x_saved = np.asarray(
            dataset.variables[
                "D_x"
            ][:],
            dtype=float,
        )

        D_y_saved = np.asarray(
            dataset.variables[
                "D_y"
            ][:],
            dtype=float,
        )

        grad_D_saved = np.asarray(
            dataset.variables[
                "grad_D_magnitude"
            ][:],
            dtype=float,
        )

        assert np.allclose(
            D_x_saved,
            0.0,
        )

        assert np.allclose(
            D_y_saved,
            0.0,
        )

        assert np.allclose(
            grad_D_saved,
            0.0,
        )


        # =============================================================
        # Constant theta equal to C_theta must have zero fixed-trace
        # bounded gradient.
        # =============================================================

        theta_x_saved = np.asarray(
            dataset.variables[
                "theta_x"
            ][:],
            dtype=float,
        )

        theta_y_saved = np.asarray(
            dataset.variables[
                "theta_y"
            ][:],
            dtype=float,
        )

        grad_theta_saved = np.asarray(
            dataset.variables[
                "grad_theta_magnitude"
            ][:],
            dtype=float,
        )

        assert np.allclose(
            theta_x_saved,
            0.0,
        )

        assert np.allclose(
            theta_y_saved,
            0.0,
        )

        assert np.allclose(
            grad_theta_saved,
            0.0,
        )


        # =============================================================
        # Gradient magnitude identities.
        # =============================================================

        assert np.allclose(
            grad_D_saved,
            np.hypot(
                D_x_saved,
                D_y_saved,
            ),
        )

        assert np.allclose(
            grad_theta_saved,
            np.hypot(
                theta_x_saved,
                theta_y_saved,
            ),
        )


        # =============================================================
        # Energy decomposition.
        # =============================================================

        kinetic_saved = np.asarray(
            dataset.variables[
                "energy_kinetic"
            ][:],
            dtype=float,
        )

        thermal_saved = np.asarray(
            dataset.variables[
                "energy_thermal"
            ][:],
            dtype=float,
        )

        total_saved = np.asarray(
            dataset.variables[
                "energy_total"
            ][:],
            dtype=float,
        )

        assert np.allclose(
            total_saved,
            kinetic_saved
            + thermal_saved,
        )


        # =============================================================
        # Resting state has zero kinetic contribution.
        # =============================================================

        assert np.allclose(
            kinetic_saved,
            0.0,
        )


        # =============================================================
        # Thermal contribution is positive.
        # =============================================================

        assert np.all(
            thermal_saved
            > 0.0
        )


        # =============================================================
        # Therefore total equals thermal for the resting state.
        # =============================================================

        assert np.allclose(
            total_saved,
            thermal_saved,
        )


        # =============================================================
        # Expected resting-state thermal energy.
        #
        # E_T =
        #
        #     1/2
        #     sum(
        #         gamma**2
        #         * D**2
        #     )
        #     dx dy.
        # =============================================================

        expected_thermal = (
            0.5
            * np.sum(
                np.full(
                    (
                        nx,
                        ny,
                    ),
                    p.C_gamma**2
                    * p.D_ref**2,
                    dtype=float,
                )
            )
            * dx
            * dy
        )

        assert np.allclose(
            thermal_saved,
            expected_thermal,
        )


        # =============================================================
        # Existing thermodynamic identity remains intact.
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
        # Existing thickness identity remains intact.
        # =============================================================

        xi_saved = np.asarray(
            dataset.variables[
                "xi"
            ][:],
            dtype=float,
        )

        D_saved = np.asarray(
            dataset.variables[
                "D"
            ][:],
            dtype=float,
        )

        assert np.allclose(
            D_saved,
            p.D_ref
            + xi_saved,
        )


        # =============================================================
        # Existing Jacobian identity remains intact.
        # =============================================================

        jacobian_saved = np.asarray(
            dataset.variables[
                "signed_jacobian"
            ][:],
            dtype=float,
        )

        assert np.allclose(
            jacobian_saved,
            (
                D_x_saved
                * theta_y_saved
                - D_y_saved
                * theta_x_saved
            ),
        )


        # =============================================================
        # Existing PV-source identity remains intact.
        # =============================================================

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
        # Gradient metadata.
        # =============================================================

        gradient_contract = (
            dataset.getncattr(
                "gradient_contract"
            )
        )

        assert (
            "generic bounded"
            in gradient_contract.lower()
        )

        assert (
            "c_theta"
            in gradient_contract.lower()
        )


        # =============================================================
        # D-gradient metadata must identify the generic bounded
        # derivative.
        # =============================================================

        assert (
            "generic"
            in dataset.variables[
                "D_x"
            ].long_name.lower()
        )

        assert (
            "generic"
            in dataset.variables[
                "D_y"
            ].long_name.lower()
        )


        # =============================================================
        # theta-gradient metadata must identify the fixed-trace
        # derivative.
        # =============================================================

        assert (
            "fixed-trace"
            in dataset.variables[
                "theta_x"
            ].long_name.lower()
        )

        assert (
            "fixed-trace"
            in dataset.variables[
                "theta_y"
            ].long_name.lower()
        )


        # =============================================================
        # Energy metadata.
        # =============================================================

        energy_definition = (
            dataset.getncattr(
                "energy_definition"
            )
        )

        assert (
            "epsilon"
            in energy_definition.lower()
        )

        assert (
            "gamma"
            in energy_definition.lower()
        )

        assert (
            "d**2"
            in energy_definition.lower()
        )


        # =============================================================
        # Energy must explicitly remain a diagnostic rather than an
        # unsupported exact discrete conservation claim.
        # =============================================================

        energy_status = (
            dataset.getncattr(
                "energy_status"
            )
        )

        assert (
            "diagnostic"
            in energy_status.lower()
        )

        assert (
            "not assumed"
            in energy_status.lower()
        )


        # =============================================================
        # Exact energy-component formulas must be recorded.
        # =============================================================

        assert (
            "epsilon"
            in dataset.variables[
                "energy_kinetic"
            ].formula.lower()
        )

        assert (
            "gamma"
            in dataset.variables[
                "energy_thermal"
            ].formula.lower()
        )

        assert (
            "energy_kinetic"
            in dataset.variables[
                "energy_total"
            ].formula.lower()
        )

        assert (
            "energy_thermal"
            in dataset.variables[
                "energy_total"
            ].formula.lower()
        )


        # =============================================================
        # Frozen thermal-trace metadata remains intact.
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
        # No periodic wrapping may be introduced by the output update.
        # =============================================================

        assert (
            dataset.getncattr(
                "spatial_wrapping"
            )
            == "none"
        )


        # =============================================================
        # Thermal boundary treatment remains the frozen connected-trace
        # treatment with no projection of cell-centred gamma.
        # =============================================================

        thermal_boundary_treatment = (
            dataset.getncattr(
                "thermal_boundary_treatment"
            )
        )

        assert (
            "connected"
            in thermal_boundary_treatment.lower()
        )

        assert (
            "no projection"
            in thermal_boundary_treatment.lower()
        )
