"""NetCDF output, including two-pass streaming diagnostics."""
import numpy as np
from netCDF4 import Dataset

from . import parameters as p
from . import diagnostics as dg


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


def _xy_to_yx(a):
    return np.asarray(
        a,
        dtype=np.float64,
    ).T

def _create_field(
    nc,
    name,
    fill_value=None,
):
    kwargs = {
        "compression": "zlib",
        "complevel": 2,
        "shuffle": True,
    }

    if fill_value is not None:
        kwargs["fill_value"] = (
            fill_value
        )

    return nc.createVariable(
        name,
        "f8",
        (
            "time",
            "y",
            "x",
        ),
        **kwargs,
    )


def _metadata(
    var,
    long_name,
    formula=None,
    units="1",
):
    var.long_name = long_name
    var.units = units

    if formula is not None:
        var.formula = formula

def data_saver(
    filename=None,
):
    """Write state and diagnostics; diagnostic histories are never allocated."""
    filename = (
        p.fname
        if filename is None
        else str(filename)
    )

    if p.nt < 3:
        raise ValueError(
            "two-pass second-order PV diagnostics require at least three records"
        )

    diffs = np.diff(
        p.t
    )

    record_dt = float(
        diffs[0]
    )

    if not np.allclose(
        diffs,
        record_dt,
        rtol=1e-12,
        atol=1e-15,
    ):
        raise ValueError(
            "saved times must be uniformly spaced"
        )

    with Dataset(
        filename,
        "w",
        format="NETCDF4",
    ) as nc:

        nc.createDimension(
            "x",
            p.nx,
        )

        nc.createDimension(
            "y",
            p.ny,
        )

        nc.createDimension(
            "time",
            p.nt,
        )

        coords = {
            "x": (
                "x",
                p.x,
                "scalar-centre x coordinate",
            ),
            "y": (
                "y",
                p.y,
                "scalar-centre y coordinate",
            ),
            "x_u": (
                "x",
                p.xu,
                "u-face x coordinate",
            ),
            "y_v": (
                "y",
                p.yv,
                "v-face y coordinate",
            ),
            "time": (
                "time",
                p.t,
                "model time",
            ),
        }

        for (
            name,
            (
                dim,
                values,
                long_name,
            ),
        ) in coords.items():

            var = nc.createVariable(
                name,
                "f8",
                (dim,),
            )

            var[:] = values
            var.long_name = long_name
            var.units = "1"

        state = {
            name: _create_field(
                nc,
                name,
            )
            for name in (
                "u",
                "v",
                "xi",
                "gamma",
            )
        }

        _metadata(
            state["u"],
            "x velocity at C-grid u faces",
        )

        _metadata(
            state["v"],
            "y velocity at C-grid v faces",
        )

        _metadata(
            state["xi"],
            "free-surface displacement",
        )

        _metadata(
            state["gamma"],
            "TRSW square-root model-buoyancy variable",
        )

        state["u"][:] = np.transpose(
            p.u,
            (
                2,
                1,
                0,
            ),
        )

        state["v"][:] = np.transpose(
            p.v,
            (
                2,
                1,
                0,
            ),
        )
        state["xi"][:] = np.transpose(
            p.xi,
            (
                2,
                1,
                0,
            ),
        )

        state["gamma"][:] = np.transpose(
            p.gamma,
            (
                2,
                1,
                0,
            ),
        )

        fields = {
            name: _create_field(
                nc,
                name,
                (
                    np.nan
                    if name
                    == "misalignment_angle"
                    else None
                ),
            )
            for name
            in SPATIAL_DIAGNOSTICS
        }

        series = {
            name: nc.createVariable(
                name,
                "f8",
                ("time",),
            )
            for name
            in SCALAR_DIAGNOSTICS
        }

        descriptions = {
            "D": (
                "active-layer thickness",
                "D_ref + xi",
            ),

            "theta": (
                "nondimensional model buoyancy",
                "gamma**2",
            ),

            "theta_rho": (
                "relative density contrast",
                "Fr**2 * theta",
            ),
          "rho": (
                "active-layer density",
                "rho_ref * (1-theta_rho)",
            ),

            "misalignment_angle": (
                "angle between grad(D) and grad(theta), radians on [0,pi]",
                None,
            ),

            "signed_jacobian": (
                "signed thickness-model-buoyancy Jacobian",
                "D_x*theta_y-D_y*theta_x",
            ),

            "relative_vorticity": (
                "cell-centred relative vorticity",
                "v_x-u_y",
            ),

            "total_vorticity": (
                "epsilon-weighted total vorticity",
                "f0+epsilon*relative_vorticity",
            ),

            "potential_vorticity": (
                "TRSW potential vorticity",
                "total_vorticity/D",
            ),

            "pv_source": (
                "theoretical TRSW material-PV source",
                "signed_jacobian/(2*D)",
            ),

            "material_pv_tendency": (
                "diagnosed material PV tendency",
                "q_t+u_c*q_x+v_c*q_y",
            ),

            "pv_budget_residual": (
                "PV-budget residual",
                "material_pv_tendency-pv_source",
            ),
        }

        for (
            name,
            (
                long_name,
                formula,
            ),
        ) in descriptions.items():

            _metadata(
                fields[name],
                long_name,
                formula,
                (
                    "radian"
                    if name
                    == "misalignment_angle"
                    else "1"
                ),
            )

        for (
            name,
            var,
        ) in series.items():

            var.long_name = (
                name.replace(
                    "_",
                    " ",
                )
            )

            var.units = "1"

        nc.Conventions = (
            "CF-1.10"
        )

        nc.title = (
            "Doubly-periodic flat-bottom Thermal Rotating Shallow Water model"
        )

        nc.internal_array_order = (
            "(x,y,time)"
        )

        nc.netcdf_field_order = (
            "(time,y,x)"
        )

        nc.setncattr(
            "epsilon",
            float(p.epsilon),
        )
        nc.setncattr(
            "Froude_number",
            float(p.Fr),
        )

        nc.setncattr(
            "f0",
            float(p.f0),
        )

        nc.setncattr(
            "D_ref",
            float(p.D_ref),
        )

        nc.setncattr(
            "rho_ref",
            float(p.rho_ref),
        )

        nc.setncattr(
            "diagnostic_gradient_relative_tolerance",
            float(
                p.diagnostic_gradient_relative_tolerance
            ),
        )

        nc.setncattr(
            "diagnostic_gradient_absolute_tolerance",
            float(
                p.diagnostic_gradient_absolute_tolerance
            ),
        )

        # Pass 1: state-local diagnostics, written one record at a time.
        for ts in range(
            p.nt
        ):
            local = (
                dg.instantaneous_diagnostics(
                    p.u[:, :, ts],
                    p.v[:, :, ts],
                    p.xi[:, :, ts],
                    p.gamma[:, :, ts],
                )
            )

            for name in (
                SPATIAL_DIAGNOSTICS[:10]
            ):
                values = _xy_to_yx(
                    local[name]
                )

                fields[name][ts] = (
                    np.ma.masked_invalid(
                        values
                    )
                    if name
                    == "misalignment_angle"
                    else values
                )

            metrics = (
                dg.scalar_metrics(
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
            )
            for (
                name,
                value,
            ) in metrics.items():

                series[name][ts] = (
                    value
                )

        # Pass 2: q_t uses neighbouring records; no full tendency history is allocated.
        qvar = fields[
            "potential_vorticity"
        ]

        for ts in range(
            p.nt
        ):
            if ts == 0:
                qt_yx = (
                    -3.0 * qvar[0]
                    + 4.0 * qvar[1]
                    - qvar[2]
                ) / (
                    2.0
                    * record_dt
                )

            elif ts == p.nt - 1:
                qt_yx = (
                    3.0 * qvar[-1]
                    - 4.0 * qvar[-2]
                    + qvar[-3]
                ) / (
                    2.0
                    * record_dt
                )

            else:
                qt_yx = (
                    qvar[ts + 1]
                    - qvar[ts - 1]
                ) / (
                    2.0
                    * record_dt
                )
            q = np.asarray(
                qvar[ts],
                dtype=np.float64,
            ).T

            qt = np.asarray(
                qt_yx,
                dtype=np.float64,
            ).T

            tendency = (
                dg.material_pv_tendency(
                    qt,
                    q,
                    p.u[:, :, ts],
                    p.v[:, :, ts],
                )
            )

            source = np.asarray(
                fields[
                    "pv_source"
                ][ts],
                dtype=np.float64,
            ).T

            residual = (
                tendency
                - source
            )

            fields[
                "material_pv_tendency"
            ][ts] = _xy_to_yx(
                tendency
            )

            fields[
                "pv_budget_residual"
            ][ts] = _xy_to_yx(
                residual
            )

            series[
                "material_pv_tendency_rms"
            ][ts] = dg.rms(
                tendency
            )

            series[
                "pv_budget_residual_rms"
            ][ts] = dg.rms(
                residual
            )

    print(
        "Saved TRSW output to",
        filename,
    )