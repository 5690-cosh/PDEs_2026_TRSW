"""
Two-pass NetCDF writer for the bounded solid-wall TRSW model.

Internal history ordering
-------------------------
Scalar fields:
    (x, y, time)

u:
    (x_u, y, time)

v:
    (x, y_v, time)

NetCDF ordering
---------------
Scalar fields:
    (time, y, x)

u:
    (time, y, x_u)

v:
    (time, y_v, x)

The writer preserves the staggered-grid distinction explicitly.

Instantaneous diagnostics are calculated first. The diagnosed material
PV tendency and PV-budget residual are then calculated in a second pass
because q_t requires neighbouring saved-time records.
"""

import numpy as np

from netCDF4 import Dataset

import parameters as p
import diagnostics as dg


# =====================================================================
# Output diagnostic names
# =====================================================================


SPATIAL_DIAGNOSTICS = (
    "D",
    "theta",
    "theta_rho",
    "rho",
    "misalignment_angle",
    "signed_jacobian",
    "relative_vorticity",
    "total_vorticity",
    "potential_vorticity",
    "pv_source",
    "material_pv_tendency",
    "pv_budget_residual",
)


SCALAR_DIAGNOSTICS = (
    "signed_jacobian_rms",
    "vorticity_rms",
    "vorticity_max_abs",
    "enstrophy",
    "pv_source_rms",
    "material_pv_tendency_rms",
    "pv_budget_residual_rms",
)


# =====================================================================
# NetCDF helper
# =====================================================================


def _create_float_variable(
    dataset,
    name,
    dimensions,
    fill_value=None,
):
    """
    Create a compressed double-precision NetCDF variable.
    """

    options = {
        "zlib": True,
        "complevel": 2,
        "shuffle": True,
    }

    if fill_value is not None:

        options[
            "fill_value"
        ] = fill_value

    return dataset.createVariable(
        name,
        "f8",
        dimensions,
        **options,
    )


# =====================================================================
# Main data writer
# =====================================================================


def data_saver(
    filename=None,
):
    """
    Save the complete solid-wall TRSW history and diagnostics.

    Parameters
    ----------
    filename
        Optional output filename.

        If omitted, parameters.fname is used.

    Notes
    -----
    The writer uses two diagnostic passes.

    Pass 1:
        Save prognostic fields and instantaneous diagnostics.

    Pass 2:
        Diagnose q_t, material PV tendency, and PV-budget residual.

    The saved-time derivative requires at least three records.
    """

    if filename is None:

        filename = p.fname

    filename = str(
        filename
    )


    # -----------------------------------------------------------------
    # Validate saved-time history.
    # -----------------------------------------------------------------

    if p.nt < 3:

        raise ValueError(
            "At least three saved records are required "
            "for the PV tendency diagnostic."
        )

    if len(
        p.t
    ) != p.nt:

        raise ValueError(
            "The time coordinate length does not match nt."
        )

    saved_time_differences = np.diff(
        p.t
    )

    if not np.all(
        np.isfinite(
            saved_time_differences
        )
    ):

        raise ValueError(
            "The saved-time coordinate contains non-finite intervals."
        )

    if np.any(
        saved_time_differences <= 0.0
    ):

        raise ValueError(
            "The saved-time coordinate must be strictly increasing."
        )

    record_dt = float(
        saved_time_differences[
            0
        ]
    )

    if not np.allclose(
        saved_time_differences,
        record_dt,
        rtol=1.0e-12,
        atol=1.0e-14,
    ):

        raise ValueError(
            "The PV temporal derivative currently requires "
            "uniform saved-time spacing."
        )


    # -----------------------------------------------------------------
    # Validate prognostic history shapes.
    # -----------------------------------------------------------------

    expected_u_shape = (
        p.nx + 1,
        p.ny,
        p.nt,
    )

    expected_v_shape = (
        p.nx,
        p.ny + 1,
        p.nt,
    )

    expected_scalar_shape = (
        p.nx,
        p.ny,
        p.nt,
    )

    if p.u.shape != expected_u_shape:

        raise ValueError(
            "u history has an incompatible shape."
        )

    if p.v.shape != expected_v_shape:

        raise ValueError(
            "v history has an incompatible shape."
        )

    if p.xi.shape != expected_scalar_shape:

        raise ValueError(
            "xi history has an incompatible shape."
        )

    if p.gamma.shape != expected_scalar_shape:

        raise ValueError(
            "gamma history has an incompatible shape."
        )


    # -----------------------------------------------------------------
    # Create NetCDF file.
    # -----------------------------------------------------------------

    with Dataset(
        filename,
        "w",
        format="NETCDF4",
    ) as dataset:


        # =============================================================
        # Dimensions
        # =============================================================

        dataset.createDimension(
            "x",
            p.nx,
        )

        dataset.createDimension(
            "y",
            p.ny,
        )

        dataset.createDimension(
            "x_u",
            p.nx + 1,
        )

        dataset.createDimension(
            "y_v",
            p.ny + 1,
        )

        dataset.createDimension(
            "time",
            p.nt,
        )


        # =============================================================
        # Coordinates
        # =============================================================

        x_variable = (
            dataset.createVariable(
                "x",
                "f8",
                (
                    "x",
                ),
            )
        )

        y_variable = (
            dataset.createVariable(
                "y",
                "f8",
                (
                    "y",
                ),
            )
        )

        xu_variable = (
            dataset.createVariable(
                "x_u",
                "f8",
                (
                    "x_u",
                ),
            )
        )

        yv_variable = (
            dataset.createVariable(
                "y_v",
                "f8",
                (
                    "y_v",
                ),
            )
        )

        time_variable = (
            dataset.createVariable(
                "time",
                "f8",
                (
                    "time",
                ),
            )
        )


        x_variable[:] = p.x
        y_variable[:] = p.y
        xu_variable[:] = p.xu
        yv_variable[:] = p.yv
        time_variable[:] = p.t


        # -------------------------------------------------------------
        # Coordinate metadata.
        # -------------------------------------------------------------

        x_variable.long_name = (
            "scalar-cell-centre x coordinate"
        )

        y_variable.long_name = (
            "scalar-cell-centre y coordinate"
        )

        xu_variable.long_name = (
            "u-face x coordinate"
        )

        yv_variable.long_name = (
            "v-face y coordinate"
        )

        time_variable.long_name = (
            "nondimensional time"
        )

        x_variable.units = "1"
        y_variable.units = "1"
        xu_variable.units = "1"
        yv_variable.units = "1"
        time_variable.units = "1"


        # =============================================================
        # Prognostic variables
        # =============================================================

        u_variable = (
            _create_float_variable(
                dataset,
                "u",
                (
                    "time",
                    "y",
                    "x_u",
                ),
            )
        )

        v_variable = (
            _create_float_variable(
                dataset,
                "v",
                (
                    "time",
                    "y_v",
                    "x",
                ),
            )
        )

        xi_variable = (
            _create_float_variable(
                dataset,
                "xi",
                (
                    "time",
                    "y",
                    "x",
                ),
            )
        )

        gamma_variable = (
            _create_float_variable(
                dataset,
                "gamma",
                (
                    "time",
                    "y",
                    "x",
                ),
            )
        )


        # -------------------------------------------------------------
        # Convert internal ordering to NetCDF ordering.
        # -------------------------------------------------------------

        u_variable[:] = (
            p.u.transpose(
                2,
                1,
                0,
            )
        )

        v_variable[:] = (
            p.v.transpose(
                2,
                1,
                0,
            )
        )

        xi_variable[:] = (
            p.xi.transpose(
                2,
                1,
                0,
            )
        )

        gamma_variable[:] = (
            p.gamma.transpose(
                2,
                1,
                0,
            )
        )


        # -------------------------------------------------------------
        # Prognostic metadata.
        # -------------------------------------------------------------

        u_variable.long_name = (
            "zonal velocity on bounded C-grid vertical faces"
        )

        v_variable.long_name = (
            "meridional velocity on bounded C-grid horizontal faces"
        )

        xi_variable.long_name = (
            "free-surface displacement"
        )

        gamma_variable.long_name = (
            "prognostic square-root model-buoyancy variable"
        )

        u_variable.units = "1"
        v_variable.units = "1"
        xi_variable.units = "1"
        gamma_variable.units = "1"


        # =============================================================
        # Spatial diagnostic variables
        # =============================================================

        spatial_variables = {}

        for name in SPATIAL_DIAGNOSTICS:

            if name == "misalignment_angle":

                spatial_variables[
                    name
                ] = (
                    _create_float_variable(
                        dataset,
                        name,
                        (
                            "time",
                            "y",
                            "x",
                        ),
                        fill_value=np.nan,
                    )
                )

            else:

                spatial_variables[
                    name
                ] = (
                    _create_float_variable(
                        dataset,
                        name,
                        (
                            "time",
                            "y",
                            "x",
                        ),
                    )
                )


        # =============================================================
        # Scalar diagnostic time series
        # =============================================================

        scalar_variables = {}

        for name in SCALAR_DIAGNOSTICS:

            scalar_variables[
                name
            ] = (
                dataset.createVariable(
                    name,
                    "f8",
                    (
                        "time",
                    ),
                )
            )


        # =============================================================
        # Global metadata
        # =============================================================

        dataset.title = (
            "Solid-wall Thermal Rotating Shallow Water model"
        )

        dataset.model = (
            "two-dimensional single-layer flat-bottom TRSW"
        )

        dataset.grid = (
            "bounded Arakawa C-grid"
        )

        dataset.time_integrator = (
            "classical four-stage RK4"
        )

        dataset.wall_conditions = (
            "n dot u = 0; "
            "n cross grad(theta) = 0"
        )

        dataset.velocity_boundary_treatment = (
            "wall-normal velocity values and tendencies are "
            "constrained exactly to zero at every RK4 stage"
        )

        dataset.thermal_boundary_treatment = (
            "one immutable connected geometric thermal trace; "
            "no projection of cell-centred gamma"
        )

        dataset.thermal_trace_interpretation = (
            "C_theta and C_gamma are geometric boundary traces "
            "used by wall-aware scalar stencils"
        )

        dataset.normal_gradient_interpretation = (
            "zero wall-normal velocity does not imply zero normal "
            "thermal-pressure or buoyancy gradient"
        )

        dataset.thickness_definition = (
            "D = D_ref + xi"
        )

        dataset.theta_definition = (
            "theta = gamma**2"
        )

        dataset.theta_rho_definition = (
            "theta_rho = Fr**2 * theta"
        )

        dataset.density_definition = (
            "rho = rho_ref * (1 - theta_rho)"
        )

        dataset.relative_vorticity_definition = (
            "zeta = v_x - u_y"
        )

        dataset.total_vorticity_definition = (
            "total_vorticity = f0 + epsilon * zeta"
        )

        dataset.pv_definition = (
            "q = (f0 + epsilon * zeta) / D"
        )

        dataset.jacobian_definition = (
            "J(D,theta) = D_x*theta_y - D_y*theta_x"
        )

        dataset.pv_source_definition = (
            "pv_source = J(D,theta) / (2*D)"
        )

        dataset.pv_budget_residual_definition = (
            "pv_budget_residual = "
            "material_pv_tendency - pv_source"
        )

        dataset.spatial_wrapping = (
            "none"
        )


        # =============================================================
        # Scalar model parameters
        # =============================================================

        dataset.setncattr(
            "epsilon",
            float(
                p.epsilon
            ),
        )

        dataset.setncattr(
            "Froude_number",
            float(
                p.Fr
            ),
        )

        dataset.setncattr(
            "f0",
            float(
                p.f0
            ),
        )

        dataset.setncattr(
            "D_ref",
            float(
                p.D_ref
            ),
        )

        dataset.setncattr(
            "rho_ref",
            float(
                p.rho_ref
            ),
        )

        dataset.setncattr(
            "C_theta",
            float(
                p.C_theta
            ),
        )

        dataset.setncattr(
            "C_gamma",
            float(
                p.C_gamma
            ),
        )

        dataset.setncattr(
            "dx",
            float(
                p.dx
            ),
        )

        dataset.setncattr(
            "dy",
            float(
                p.dy
            ),
        )

        dataset.setncattr(
            "saved_time_interval",
            record_dt,
        )


        # =============================================================
        # Diagnostic metadata
        # =============================================================

        spatial_variables[
            "D"
        ].long_name = (
            "total active-layer thickness"
        )

        spatial_variables[
            "theta"
        ].long_name = (
            "model buoyancy gamma squared"
        )

        spatial_variables[
            "theta_rho"
        ].long_name = (
            "physical relative-density contrast"
        )

        spatial_variables[
            "rho"
        ].long_name = (
            "diagnosed active-layer density"
        )

        spatial_variables[
            "misalignment_angle"
        ].long_name = (
            "angle between grad(D) and grad(theta)"
        )

        spatial_variables[
            "misalignment_angle"
        ].units = (
            "radian"
        )

        spatial_variables[
            "signed_jacobian"
        ].long_name = (
            "signed thickness-buoyancy Jacobian"
        )

        spatial_variables[
            "relative_vorticity"
        ].long_name = (
            "scalar-centred relative vorticity"
        )

        spatial_variables[
            "total_vorticity"
        ].long_name = (
            "f0 plus epsilon times relative vorticity"
        )

        spatial_variables[
            "potential_vorticity"
        ].long_name = (
            "TRSW potential vorticity"
        )

        spatial_variables[
            "pv_source"
        ].long_name = (
            "theoretical TRSW PV source"
        )

        spatial_variables[
            "material_pv_tendency"
        ].long_name = (
            "diagnosed material PV tendency"
        )

        spatial_variables[
            "pv_budget_residual"
        ].long_name = (
            "diagnosed PV-budget residual"
        )


        # =============================================================
        # Pass 1:
        #
        # instantaneous diagnostics
        # =============================================================

        for ts in range(
            p.nt
        ):

            diagnostics = (
                dg.instantaneous_diagnostics(
                    p.u[
                        :,
                        :,
                        ts,
                    ],
                    p.v[
                        :,
                        :,
                        ts,
                    ],
                    p.xi[
                        :,
                        :,
                        ts,
                    ],
                    p.gamma[
                        :,
                        :,
                        ts,
                    ],
                )
            )


            # ---------------------------------------------------------
            # Save instantaneous spatial diagnostics.
            #
            # Internal:
            #
            #     (x, y)
            #
            # NetCDF:
            #
            #     (y, x)
            # ---------------------------------------------------------

            for name in (
                "D",
                "theta",
                "theta_rho",
                "rho",
                "misalignment_angle",
                "signed_jacobian",
                "relative_vorticity",
                "total_vorticity",
                "potential_vorticity",
                "pv_source",
            ):

                field_yx = (
                    diagnostics[
                        name
                    ].T
                )

                if name == "misalignment_angle":

                    spatial_variables[
                        name
                    ][
                        ts
                    ] = (
                        np.ma.masked_invalid(
                            field_yx
                        )
                    )

                else:

                    spatial_variables[
                        name
                    ][
                        ts
                    ] = field_yx


            # ---------------------------------------------------------
            # Instantaneous scalar metrics.
            # ---------------------------------------------------------

            metrics = (
                dg.scalar_metrics(
                    diagnostics[
                        "signed_jacobian"
                    ],
                    diagnostics[
                        "relative_vorticity"
                    ],
                    diagnostics[
                        "pv_source"
                    ],
                )
            )

            for (
                name,
                value,
            ) in metrics.items():

                scalar_variables[
                    name
                ][
                    ts
                ] = value


        # =============================================================
        # Pass 2:
        #
        # diagnosed material PV tendency and residual
        # =============================================================

        q_variable = (
            spatial_variables[
                "potential_vorticity"
            ]
        )

        source_variable = (
            spatial_variables[
                "pv_source"
            ]
        )


        for ts in range(
            p.nt
        ):


            # ---------------------------------------------------------
            # Second-order saved-time derivative.
            #
            # NetCDF q ordering is (time, y, x).
            # ---------------------------------------------------------

            if ts == 0:

                q_t_yx = (
                    -3.0
                    * q_variable[
                        0
                    ]
                    + 4.0
                    * q_variable[
                        1
                    ]
                    - q_variable[
                        2
                    ]
                ) / (
                    2.0
                    * record_dt
                )

            elif ts == (
                p.nt - 1
            ):

                q_t_yx = (
                    3.0
                    * q_variable[
                        -1
                    ]
                    - 4.0
                    * q_variable[
                        -2
                    ]
                    + q_variable[
                        -3
                    ]
                ) / (
                    2.0
                    * record_dt
                )

            else:

                q_t_yx = (
                    q_variable[
                        ts + 1
                    ]
                    - q_variable[
                        ts - 1
                    ]
                ) / (
                    2.0
                    * record_dt
                )


            # ---------------------------------------------------------
            # Convert back to internal scalar ordering (x, y).
            # ---------------------------------------------------------

            q = (
                np.asarray(
                    q_variable[
                        ts
                    ],
                    dtype=float,
                ).T
            )

            q_t = (
                np.asarray(
                    q_t_yx,
                    dtype=float,
                ).T
            )


            # ---------------------------------------------------------
            # Material PV tendency.
            # ---------------------------------------------------------

            material_tendency = (
                dg.material_pv_tendency(
                    q_t,
                    q,
                    p.u[
                        :,
                        :,
                        ts,
                    ],
                    p.v[
                        :,
                        :,
                        ts,
                    ],
                )
            )


            # ---------------------------------------------------------
            # Theoretical PV source.
            # ---------------------------------------------------------

            source = (
                np.asarray(
                    source_variable[
                        ts
                    ],
                    dtype=float,
                ).T
            )


            # ---------------------------------------------------------
            # PV-budget residual.
            # ---------------------------------------------------------

            residual = (
                material_tendency
                - source
            )


            # ---------------------------------------------------------
            # Save spatial fields.
            # ---------------------------------------------------------

            spatial_variables[
                "material_pv_tendency"
            ][
                ts
            ] = (
                material_tendency.T
            )

            spatial_variables[
                "pv_budget_residual"
            ][
                ts
            ] = (
                residual.T
            )


            # ---------------------------------------------------------
            # Save scalar metrics.
            # ---------------------------------------------------------

            scalar_variables[
                "material_pv_tendency_rms"
            ][
                ts
            ] = (
                dg.rms(
                    material_tendency
                )
            )

            scalar_variables[
                "pv_budget_residual_rms"
            ][
                ts
            ] = (
                dg.rms(
                    residual
                )
            )


    print(
        "Saved",
        filename,
    )

