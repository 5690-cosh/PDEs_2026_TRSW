"""NetCDF output for the solid-wall TRSW model.

The saver preserves the diagnostic structure of the authoritative periodic
implementation while adapting the coordinate dimensions to the bounded
Arakawa C-grid.

Internal prognostic ordering:

    scalar fields : (x, y, time)
    u             : (x_u, y, time)
    v             : (x, y_v, time)

NetCDF ordering:

    scalar fields : (time, y, x)
    u             : (time, y, x_u)
    v             : (time, y_v, x)

The PV budget is evaluated in two passes:

1. Compute and save all instantaneous diagnostics, including q.
2. Use the saved q history to diagnose q_t, the material PV tendency,
   and the PV-budget residual.
"""

import numpy as np

from netCDF4 import Dataset

import parameters as p
import diagnostics as dg


# ---------------------------------------------------------------------
# Spatial scalar-centred diagnostics.
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# Scalar time-series diagnostics.
# ---------------------------------------------------------------------

SCALAR_DIAGNOSTICS = (
    "signed_jacobian_rms",
    "vorticity_rms",
    "vorticity_max_abs",
    "enstrophy",
    "pv_source_rms",
    "material_pv_tendency_rms",
    "pv_budget_residual_rms",
)


def _field(
    nc,
    name,
    dimensions,
    fill_value=None,
):
    """Create a compressed float64 NetCDF variable."""

    options = {
        "zlib": True,
        "complevel": 2,
        "shuffle": True,
    }

    if fill_value is not None:
        options["fill_value"] = fill_value

    return nc.createVariable(
        name,
        "f8",
        dimensions,
        **options,
    )


def data_saver(
    filename=None,
):
    """Save prognostic fields and diagnostics to NetCDF.

    Parameters
    ----------
    filename : str or path-like, optional
        Output filename. If omitted, ``parameters.fname`` is used.

    Notes
    -----
    The PV-budget diagnostics require at least three saved time
    records because second-order temporal derivatives are used.

    The saved PV definitions are

        total_vorticity
            =
            f0
            + epsilon * relative_vorticity,

        potential_vorticity
            =
            total_vorticity / D,

        pv_source
            =
            signed_jacobian / (2 D),

        material_pv_tendency
            =
            q_t
            + u_c q_x
            + v_c q_y,

        pv_budget_residual
            =
            material_pv_tendency
            - pv_source.
    """

    if filename is None:
        filename = p.fname
    else:
        filename = str(filename)

    # =============================================================
    # Validate the saved time axis.
    # =============================================================

    if p.nt < 3:
        raise ValueError(
            "PV tendency diagnostics require "
            "at least three time records"
        )

    time_differences = np.diff(p.t)

    record_dt = float(
        time_differences[0]
    )

    if not np.allclose(
        time_differences,
        record_dt,
        rtol=1.0e-12,
        atol=1.0e-15,
    ):
        raise ValueError(
            "saved times must be "
            "uniformly spaced"
        )

    # =============================================================
    # Create NetCDF file.
    # =============================================================

    with Dataset(
        filename,
        "w",
        format="NETCDF4",
    ) as nc:

        # =========================================================
        # Dimensions.
        # =========================================================

        nc.createDimension(
            "x",
            p.nx,
        )

        nc.createDimension(
            "y",
            p.ny,
        )

        nc.createDimension(
            "x_u",
            p.nx + 1,
        )

        nc.createDimension(
            "y_v",
            p.ny + 1,
        )

        nc.createDimension(
            "time",
            p.nt,
        )

        # =========================================================
        # Coordinate variables.
        # =========================================================

        coordinate_data = (
            (
                "x",
                "x",
                p.x,
                "scalar-centre x coordinate",
            ),
            (
                "y",
                "y",
                p.y,
                "scalar-centre y coordinate",
            ),
            (
                "x_u",
                "x_u",
                p.xu,
                "u-face x coordinate including walls",
            ),
            (
                "y_v",
                "y_v",
                p.yv,
                "v-face y coordinate including walls",
            ),
            (
                "time",
                "time",
                p.t,
                "model time",
            ),
        )

        for (
            name,
            dimension,
            values,
            long_name,
        ) in coordinate_data:

            variable = nc.createVariable(
                name,
                "f8",
                (dimension,),
            )

            variable[:] = values

            variable.long_name = long_name
            variable.units = "1"

        # =========================================================
        # Prognostic variables.
        # =========================================================

        u_variable = _field(
            nc,
            "u",
            (
                "time",
                "y",
                "x_u",
            ),
        )

        v_variable = _field(
            nc,
            "v",
            (
                "time",
                "y_v",
                "x",
            ),
        )

        xi_variable = _field(
            nc,
            "xi",
            (
                "time",
                "y",
                "x",
            ),
        )

        gamma_variable = _field(
            nc,
            "gamma",
            (
                "time",
                "y",
                "x",
            ),
        )

        # ---------------------------------------------------------
        # Convert internal ordering to NetCDF ordering.
        #
        # Internal:
        #
        #     u     : (x_u, y, time)
        #     v     : (x, y_v, time)
        #     xi    : (x, y, time)
        #     gamma : (x, y, time)
        #
        # NetCDF:
        #
        #     u     : (time, y, x_u)
        #     v     : (time, y_v, x)
        #     scalar: (time, y, x)
        # ---------------------------------------------------------

        u_variable[:] = np.transpose(
            p.u,
            (
                2,
                1,
                0,
            ),
        )

        v_variable[:] = np.transpose(
            p.v,
            (
                2,
                1,
                0,
            ),
        )

        xi_variable[:] = np.transpose(
            p.xi,
            (
                2,
                1,
                0,
            ),
        )

        gamma_variable[:] = np.transpose(
            p.gamma,
            (
                2,
                1,
                0,
            ),
        )

        # ---------------------------------------------------------
        # Prognostic metadata.
        # ---------------------------------------------------------

        u_variable.long_name = (
            "x velocity at bounded "
            "C-grid u faces"
        )

        v_variable.long_name = (
            "y velocity at bounded "
            "C-grid v faces"
        )

        xi_variable.long_name = (
            "free-surface displacement"
        )

        gamma_variable.long_name = (
            "TRSW square-root "
            "model-buoyancy variable"
        )

        u_variable.units = "1"
        v_variable.units = "1"
        xi_variable.units = "1"
        gamma_variable.units = "1"

        # =========================================================
        # Spatial diagnostic variables.
        # =========================================================

        spatial_variables = {}

        for name in SPATIAL_DIAGNOSTICS:

            if name == "misalignment_angle":

                spatial_variables[name] = _field(
                    nc,
                    name,
                    (
                        "time",
                        "y",
                        "x",
                    ),
                    fill_value=np.nan,
                )

            else:

                spatial_variables[name] = _field(
                    nc,
                    name,
                    (
                        "time",
                        "y",
                        "x",
                    ),
                )

        # =========================================================
        # Scalar diagnostic time series.
        # =========================================================

        scalar_variables = {}

        for name in SCALAR_DIAGNOSTICS:

            scalar_variables[name] = nc.createVariable(
                name,
                "f8",
                ("time",),
            )

        # =========================================================
        # Diagnostic formulas.
        # =========================================================

        formulas = {
            "D":
                "D_ref + xi",

            "theta":
                "gamma**2",

            "theta_rho":
                "Fr**2 * theta",

            "rho":
                "rho_ref * (1 - theta_rho)",

            "misalignment_angle":
                "angle(grad(D), grad(theta))",

            "signed_jacobian":
                (
                    "D_x * theta_y "
                    "- D_y * theta_x"
                ),

            "relative_vorticity":
                "v_x - u_y",

            "total_vorticity":
                (
                    "f0 + epsilon * "
                    "relative_vorticity"
                ),

            "potential_vorticity":
                "total_vorticity / D",

            "pv_source":
                (
                    "signed_jacobian / "
                    "(2 * D)"
                ),

            "material_pv_tendency":
                (
                    "q_t + "
                    "u_center * q_x + "
                    "v_center * q_y"
                ),

            "pv_budget_residual":
                (
                    "material_pv_tendency "
                    "- pv_source"
                ),
        }

        # =========================================================
        # Spatial diagnostic metadata.
        # =========================================================

        for (
            name,
            variable,
        ) in spatial_variables.items():

            variable.long_name = name.replace(
                "_",
                " ",
            )

            if name == "misalignment_angle":
                variable.units = "radian"
            else:
                variable.units = "1"

            variable.formula = formulas[name]

        # =========================================================
        # Scalar diagnostic metadata.
        # =========================================================

        for (
            name,
            variable,
        ) in scalar_variables.items():

            variable.long_name = name.replace(
                "_",
                " ",
            )

            variable.units = "1"

        # =========================================================
        # Global metadata.
        # =========================================================

        nc.Conventions = "CF-1.10"

        nc.title = (
            "Closed-basin solid-wall "
            "Thermal Rotating "
            "Shallow Water model"
        )

        nc.internal_array_order = (
            "scalar (x,y,time); "
            "u (x_u,y,time); "
            "v (x,y_v,time)"
        )

        nc.netcdf_scalar_order = (
            "(time,y,x)"
        )

        nc.wall_conditions = (
            "n dot u = 0; "
            "n cross grad(theta) = 0"
        )

        nc.thermal_boundary_treatment = (
            "fixed connected boundary "
            "trace used by wall-aware "
            "stencils; no stagewise "
            "projection"
        )

        nc.grid_description = (
            "bounded Arakawa C-grid; "
            "scalar centres lie half a "
            "cell inside the walls; "
            "u and v normal faces include "
            "the physical walls"
        )

        nc.pv_definition = (
            "q = "
            "(f0 + epsilon*zeta) / D"
        )

        nc.pv_source_definition = (
            "J(D,theta) / (2*D)"
        )

        # ---------------------------------------------------------
        # Model parameters as global attributes.
        # ---------------------------------------------------------

        parameter_attributes = (
            (
                "epsilon",
                p.epsilon,
            ),
            (
                "Froude_number",
                p.Fr,
            ),
            (
                "f0",
                p.f0,
            ),
            (
                "D_ref",
                p.D_ref,
            ),
            (
                "rho_ref",
                p.rho_ref,
            ),
            (
                "C_theta",
                p.C_theta,
            ),
            (
                "C_gamma",
                p.C_gamma,
            ),
        )

        for (
            name,
            value,
        ) in parameter_attributes:

            nc.setncattr(
                name,
                float(value),
            )

        # =========================================================
        # PASS 1
        #
        # Instantaneous diagnostics.
        #
        # This pass computes all diagnostics that depend only on one
        # completed prognostic state.
        # =========================================================

        for ts in range(
            p.nt
        ):

            local = dg.instantaneous_diagnostics(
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

            # -----------------------------------------------------
            # Save the first ten spatial diagnostics.
            #
            # The final two diagnostics,
            #
            #     material_pv_tendency
            #     pv_budget_residual
            #
            # require q_t and are therefore written in pass 2.
            # -----------------------------------------------------

            for name in SPATIAL_DIAGNOSTICS[:10]:

                array_yx = np.asarray(
                    local[name]
                ).T

                if name == "misalignment_angle":

                    spatial_variables[name][ts] = (
                        np.ma.masked_invalid(
                            array_yx
                        )
                    )

                else:

                    spatial_variables[name][ts] = (
                        array_yx
                    )

            # -----------------------------------------------------
            # Instantaneous scalar metrics.
            # -----------------------------------------------------

            metrics = dg.scalar_metrics(
                local[
                    "signed_jacobian"
                ],
                local[
                    "relative_vorticity"
                ],
                local[
                    "pv_source"
                ],
            )

            for (
                name,
                value,
            ) in metrics.items():

                scalar_variables[name][ts] = value

        # =========================================================
        # PASS 2
        #
        # Temporal PV derivative and PV-budget diagnostics.
        #
        # q has already been written for every time record.
        # =========================================================

        q_variable = spatial_variables[
            "potential_vorticity"
        ]

        for ts in range(
            p.nt
        ):

            # -----------------------------------------------------
            # Second-order temporal derivative.
            #
            # NetCDF q ordering is
            #
            #     (time, y, x).
            # -----------------------------------------------------

            if ts == 0:

                q_t_yx = (
                    -3.0
                    * q_variable[0]
                    + 4.0
                    * q_variable[1]
                    - q_variable[2]
                ) / (
                    2.0
                    * record_dt
                )

            elif ts == p.nt - 1:

                q_t_yx = (
                    3.0
                    * q_variable[-1]
                    - 4.0
                    * q_variable[-2]
                    + q_variable[-3]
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

            # -----------------------------------------------------
            # Convert back to internal (x, y) ordering.
            # -----------------------------------------------------

            q = np.asarray(
                q_variable[ts]
            ).T

            q_t = np.asarray(
                q_t_yx
            ).T

            # -----------------------------------------------------
            # Diagnosed material PV tendency.
            #
            #     Dq/Dt =
            #
            #         q_t
            #         + u_c q_x
            #         + v_c q_y.
            # -----------------------------------------------------

            tendency = dg.material_pv_tendency(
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

            # -----------------------------------------------------
            # Theoretical PV source.
            # -----------------------------------------------------

            source = np.asarray(
                spatial_variables[
                    "pv_source"
                ][ts]
            ).T

            # -----------------------------------------------------
            # PV-budget residual.
            #
            #     residual =
            #
            #         diagnosed material tendency
            #         - theoretical source.
            # -----------------------------------------------------

            residual = (
                tendency
                - source
            )

            # -----------------------------------------------------
            # Save spatial PV-budget diagnostics.
            # -----------------------------------------------------

            spatial_variables[
                "material_pv_tendency"
            ][ts] = tendency.T

            spatial_variables[
                "pv_budget_residual"
            ][ts] = residual.T

            # -----------------------------------------------------
            # Save scalar PV-budget metrics.
            # -----------------------------------------------------

            scalar_variables[
                "material_pv_tendency_rms"
            ][ts] = dg.rms(
                tendency
            )

            scalar_variables[
                "pv_budget_residual_rms"
            ][ts] = dg.rms(
                residual
            )

    print(
        "Saved solid-wall TRSW "
        "output to",
        filename,
    )