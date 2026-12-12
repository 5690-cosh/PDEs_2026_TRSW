"""
NetCDF output for the bounded solid-wall TRSW model.

The staggered schema is preserved:

    u(time, y, x_u)

    v(time, y_v, x)

    scalar fields(time, y, x)

The writer preserves the frozen solid-wall numerical design.

New saved diagnostics
---------------------
The following bounded gradient fields are saved directly:

    D_x
    D_y
    grad_D_magnitude

    theta_x
    theta_y
    grad_theta_magnitude

The thickness gradient uses the generic bounded scalar derivative.

The theta gradient uses the fixed connected geometric thermal trace
C_theta.

The frozen-design energy diagnostic is also saved as three scalar time
series:

    energy_kinetic
    energy_thermal
    energy_total

with

    energy_total =
        energy_kinetic
        + energy_thermal

and

    E =
        1/2 integral [
            epsilon * D * (u_c**2 + v_c**2)
            + gamma**2 * D**2
        ] dA.

Scalar-centred velocities are obtained only from adjacent bounded
C-grid faces.

No additional physical terms are introduced.

The writer uses two diagnostic passes.

Pass 1
------
Save prognostic fields, instantaneous spatial diagnostics, gradient
diagnostics, scalar metrics, and energy.

Pass 2
------
Diagnose q_t, material PV tendency, and PV-budget residual.

No periodic wrapping is used.
"""

from __future__ import annotations

from pathlib import Path
import os
import time

import numpy as np

from netCDF4 import Dataset

import parameters as p
import diagnostics as dg


# =====================================================================
# State-local spatial diagnostics
# =====================================================================


STATE_LOCAL_DIAGNOSTICS = (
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
    "D_x",
    "D_y",
    "grad_D_magnitude",
    "theta_x",
    "theta_y",
    "grad_theta_magnitude",
)


# =====================================================================
# Complete spatial diagnostic list
# =====================================================================


SPATIAL_DIAGNOSTICS = (
    STATE_LOCAL_DIAGNOSTICS
    + (
        "material_pv_tendency",
        "pv_budget_residual",
    )
)


# =====================================================================
# Scalar diagnostic time series
# =====================================================================


SCALAR_DIAGNOSTICS = (
    "signed_jacobian_rms",
    "vorticity_rms",
    "vorticity_max_abs",
    "enstrophy",
    "circulation_positive",
    "circulation_negative",
    "circulation_net",
    "pv_source_rms",
    "material_pv_tendency_rms",
    "pv_budget_residual_rms",
    "energy_kinetic",
    "energy_thermal",
    "energy_total",
)


# =====================================================================
# Array-order helper
# =====================================================================


def _xy_to_yx(
    field,
):
    """
    Convert an internal scalar field from

        (x, y)

    to NetCDF ordering

        (y, x).
    """

    return (
        np.asarray(
            field,
            dtype=float,
        ).T
    )


# =====================================================================
# NetCDF variable helpers
# =====================================================================


def _create_scalar_field(
    dataset,
    name,
    fill_value=None,
):
    """
    Create a compressed scalar-centred NetCDF field.

    Dimensions are

        (time, y, x).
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

    return (
        dataset.createVariable(
            name,
            "f8",
            (
                "time",
                "y",
                "x",
            ),
            **options,
        )
    )


def _metadata(
    variable,
    long_name,
    formula=None,
    units="1",
):
    """
    Attach common metadata to a NetCDF variable.
    """

    variable.long_name = (
        long_name
    )

    variable.units = (
        units
    )

    if formula is not None:

        variable.formula = (
            formula
        )


# =====================================================================
# Lightweight output for spatial and temporal refinement studies
# =====================================================================

def _save_prognostic_only(filename, record_dt, compression=2, progress_every=100):
    """Save only prognostic histories and complete run metadata.

    The saved C-grid state is sufficient for RHS PV-budget postprocessing.
    No instantaneous diagnostic arrays or saved-time PV pass are created.
    """
    started = time.perf_counter()
    with Dataset(filename, "w", format="NETCDF4") as dataset:
        for name, length in (("x", p.nx), ("y", p.ny),
                             ("x_u", p.nx + 1), ("y_v", p.ny + 1),
                             ("time", p.nt)):
            dataset.createDimension(name, length)
        for name, values in (("x", p.x), ("y", p.y),
                             ("x_u", p.xu), ("y_v", p.yv), ("time", p.t)):
            v = dataset.createVariable(name, "f8", (name,))
            v[:] = np.asarray(values, dtype=float)
            v.units = "1"
        definitions = (
            ("u", ("time", "y", "x_u"), p.u),
            ("v", ("time", "y_v", "x"), p.v),
            ("xi", ("time", "y", "x"), p.xi),
            ("gamma", ("time", "y", "x"), p.gamma),
        )
        vars_out = {}
        for name, dimensions, _ in definitions:
            vars_out[name] = dataset.createVariable(
                name, "f8", dimensions, zlib=bool(compression),
                complevel=compression, shuffle=bool(compression),
            )
        dataset.Conventions = "CF-1.10"
        dataset.title = "Bounded solid-wall thermal rotating shallow water"
        dataset.model = "two-dimensional single-layer flat-bottom TRSW"
        dataset.grid = "bounded Arakawa C-grid"
        dataset.time_integrator = "classical four-stage RK4"
        dataset.wall_conditions = "n dot u = 0; n cross grad(theta) = 0"
        dataset.thermal_boundary_treatment = "fixed connected geometric trace"
        dataset.thickness_definition = "D = D_ref + xi"
        dataset.theta_definition = "theta = gamma**2"
        dataset.netcdf_field_order = (
            "scalar:(time,y,x); u:(time,y,x_u); v:(time,y_v,x)"
        )
        dataset.output_mode = "prognostic"
        dataset.diagnostics_status = "not saved; reconstruct in postprocessing"
        dataset.saved_time_interval = float(record_dt)
        dataset.compression_level = int(compression)
        # Preserve the physical experiment and numerical run contract.
        metadata_names = (
            "case_id", "surface_mode", "buoyancy_mode", "filament_active",
            "filament_delta_n", "xi_amplitude", "xi_sigma",
            "filament_center_x", "filament_center_y", "filament_orientation",
            "filament_length", "filament_width", "filament_delta_s",
            "rho_ref", "rho_warm", "rho_cold", "theta_rho_warm",
            "theta_rho_cold", "delta_theta_rho", "nx", "ny",
            "epsilon", "Fr", "f0", "D_ref", "dt", "t_end",
            "n_steps", "save_every", "dt_save", "n_saved_records",
            "tau_tail", "boundary_tail_max", "C_theta", "C_gamma",
            "dx", "dy",
        )
        for name in metadata_names:
            if not hasattr(p, name):
                continue
            value = getattr(p, name)
            if value is None:
                value = "not_applicable"
            elif isinstance(value, (bool, np.bool_)):
                value = str(bool(value))
            elif isinstance(value, (np.integer,)):
                value = int(value)
            elif isinstance(value, (np.floating,)):
                value = float(value)
            dataset.setncattr(name, value)
        # Write one time record at a time to bound temporary memory use.
        for k in range(p.nt):
            for name, _, values in definitions:
                vars_out[name][k, ...] = np.asarray(values[:, :, k], dtype=float).T
            if progress_every and ((k + 1) % progress_every == 0 or k + 1 == p.nt):
                print(f"[prognostic save] {k + 1}/{p.nt} records; "
                      f"elapsed={time.perf_counter()-started:.1f}s", flush=True)
    print(f"Saved prognostic-only TRSW output to {filename} "
          f"in {time.perf_counter()-started:.1f}s", flush=True)


# =====================================================================
# Main data writer
# =====================================================================


def data_saver(
    filename=None,
    mode=None,
    compression=2,
    progress_every=100,
):
    """
    Save the complete bounded solid-wall TRSW history and diagnostics.

    Parameters
    ----------
    filename
        Optional output filename.

        If omitted, parameters.fname is used.

    Notes
    -----
    The writer uses two diagnostic passes.

    Pass 1:
        Save prognostic fields, instantaneous diagnostics, bounded
        gradient diagnostics, scalar metrics, and frozen-design energy.

    Pass 2:
        Diagnose q_t, material PV tendency, and PV-budget residual.

    The saved-time derivative requires at least three records.
    """

    if mode is None:
        mode = os.environ.get("TRSW_SAVE_MODE", "full").strip().lower()
    if mode not in ("full", "prognostic"):
        raise ValueError("mode must be 'full' or 'prognostic'")
    if not isinstance(compression, int) or not 0 <= compression <= 9:
        raise ValueError("compression must be an integer from 0 to 9")
    if not isinstance(progress_every, int) or progress_every < 0:
        raise ValueError("progress_every must be a nonnegative integer")

    if filename is None:

        filename = p.fname

    filename = Path(filename).expanduser()

    # Create the case/numerical-variant directory before NetCDF opens the
    # file.  This is deliberately output handling only; it does not alter
    # model state or experiment parameters.
    filename.parent.mkdir(parents=True, exist_ok=True)

    if filename.exists() and not bool(p.overwrite):
        raise FileExistsError(
            f"Refusing to overwrite existing TRSW output: {filename}"
        )

    filename = str(filename)


    # -----------------------------------------------------------------
    # Validate saved-time history.
    # -----------------------------------------------------------------

    if p.nt < 3:

        raise ValueError(
            "Two-pass second-order PV diagnostics require "
            "at least three saved records."
        )

    if len(
        p.t
    ) != p.nt:

        raise ValueError(
            "The time coordinate length does not match nt."
        )

    saved_time_differences = (
        np.diff(
            np.asarray(
                p.t,
                dtype=float,
            )
        )
    )

    if saved_time_differences.size == 0:

        raise ValueError(
            "The saved-time coordinate is empty."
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
        atol=1.0e-15,
    ):

        raise ValueError(
            "The PV temporal derivative currently requires "
            "uniform saved-time spacing."
        )


    # -----------------------------------------------------------------
    # Validate prognostic history shapes.
    # -----------------------------------------------------------------

    expected_shapes = {
        "u": (
            p.nx + 1,
            p.ny,
            p.nt,
        ),
        "v": (
            p.nx,
            p.ny + 1,
            p.nt,
        ),
        "xi": (
            p.nx,
            p.ny,
            p.nt,
        ),
        "gamma": (
            p.nx,
            p.ny,
            p.nt,
        ),
    }

    for (
        name,
        expected_shape,
    ) in expected_shapes.items():

        actual_shape = (
            np.shape(
                getattr(
                    p,
                    name,
                )
            )
        )

        if actual_shape != expected_shape:

            raise ValueError(
                f"{name} history has shape "
                f"{actual_shape}, expected "
                f"{expected_shape}."
            )


    if mode == "prognostic":
        _save_prognostic_only(filename, record_dt,
                              compression=compression,
                              progress_every=progress_every)
        return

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

        coordinate_definitions = (
            (
                "x",
                "x",
                p.x,
                "scalar-cell-centre x coordinate",
            ),
            (
                "y",
                "y",
                p.y,
                "scalar-cell-centre y coordinate",
            ),
            (
                "x_u",
                "x_u",
                p.xu,
                "u-face x coordinate",
            ),
            (
                "y_v",
                "y_v",
                p.yv,
                "v-face y coordinate",
            ),
            (
                "time",
                "time",
                p.t,
                "nondimensional time",
            ),
        )

        for (
            name,
            dimension,
            values,
            long_name,
        ) in coordinate_definitions:

            variable = (
                dataset.createVariable(
                    name,
                    "f8",
                    (
                        dimension,
                    ),
                )
            )

            variable[:] = (
                values
            )

            variable.long_name = (
                long_name
            )

            variable.units = (
                "1"
            )


        # =============================================================
        # Prognostic variables
        # =============================================================

        u_variable = (
            dataset.createVariable(
                "u",
                "f8",
                (
                    "time",
                    "y",
                    "x_u",
                ),
                zlib=True,
                complevel=2,
                shuffle=True,
            )
        )

        v_variable = (
            dataset.createVariable(
                "v",
                "f8",
                (
                    "time",
                    "y_v",
                    "x",
                ),
                zlib=True,
                complevel=2,
                shuffle=True,
            )
        )

        xi_variable = (
            dataset.createVariable(
                "xi",
                "f8",
                (
                    "time",
                    "y",
                    "x",
                ),
                zlib=True,
                complevel=2,
                shuffle=True,
            )
        )

        gamma_variable = (
            dataset.createVariable(
                "gamma",
                "f8",
                (
                    "time",
                    "y",
                    "x",
                ),
                zlib=True,
                complevel=2,
                shuffle=True,
            )
        )


        # -------------------------------------------------------------
        # Convert internal ordering to NetCDF ordering.
        #
        # Internal:
        #
        #     u:
        #         (x_u, y, time)
        #
        #     v:
        #         (x, y_v, time)
        #
        #     scalar:
        #         (x, y, time)
        #
        # NetCDF:
        #
        #     u:
        #         (time, y, x_u)
        #
        #     v:
        #         (time, y_v, x)
        #
        #     scalar:
        #         (time, y, x)
        # -------------------------------------------------------------

        u_variable[:] = (
            np.transpose(
                p.u,
                (
                    2,
                    1,
                    0,
                ),
            )
        )

        v_variable[:] = (
            np.transpose(
                p.v,
                (
                    2,
                    1,
                    0,
                ),
            )
        )

        xi_variable[:] = (
            np.transpose(
                p.xi,
                (
                    2,
                    1,
                    0,
                ),
            )
        )

        gamma_variable[:] = (
            np.transpose(
                p.gamma,
                (
                    2,
                    1,
                    0,
                ),
            )
        )


        # -------------------------------------------------------------
        # Prognostic metadata.
        # -------------------------------------------------------------

        _metadata(
            u_variable,
            (
                "zonal velocity on bounded "
                "C-grid vertical faces"
            ),
        )

        _metadata(
            v_variable,
            (
                "meridional velocity on bounded "
                "C-grid horizontal faces"
            ),
        )

        _metadata(
            xi_variable,
            "free-surface displacement",
        )

        _metadata(
            gamma_variable,
            (
                "prognostic square-root "
                "model-buoyancy variable"
            ),
        )


        # =============================================================
        # Spatial diagnostic variables
        # =============================================================

        spatial_variables = {}

        for name in SPATIAL_DIAGNOSTICS:

            if name == "misalignment_angle":

                spatial_variables[
                    name
                ] = (
                    _create_scalar_field(
                        dataset,
                        name,
                        fill_value=np.nan,
                    )
                )

            else:

                spatial_variables[
                    name
                ] = (
                    _create_scalar_field(
                        dataset,
                        name,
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
        # Spatial diagnostic metadata
        # =============================================================

        spatial_metadata = {
            "D": (
                "total active-layer thickness",
                "D_ref + xi",
            ),
            "theta": (
                "model buoyancy",
                "gamma**2",
            ),
            "theta_rho": (
                "physical relative-density contrast",
                "Fr**2 * theta",
            ),
            "rho": (
                "diagnosed active-layer density",
                "rho_ref * (1 - theta_rho)",
            ),
            "misalignment_angle": (
                (
                    "angle between grad(D) "
                    "and grad(theta)"
                ),
                None,
            ),
            "signed_jacobian": (
                (
                    "signed thickness-buoyancy "
                    "Jacobian"
                ),
                (
                    "D_x * theta_y "
                    "- D_y * theta_x"
                ),
            ),
            "relative_vorticity": (
                (
                    "scalar-centred relative "
                    "vorticity"
                ),
                "v_x - u_y",
            ),
            "total_vorticity": (
                (
                    "epsilon-weighted total "
                    "vorticity"
                ),
                (
                    "f0 + epsilon * "
                    "relative_vorticity"
                ),
            ),
            "potential_vorticity": (
                "TRSW potential vorticity",
                "total_vorticity / D",
            ),
            "pv_source": (
                "theoretical TRSW PV source",
                (
                    "signed_jacobian "
                    "/ (2 * D)"
                ),
            ),
            "D_x": (
                (
                    "x component of the generic "
                    "bounded thickness gradient"
                ),
                (
                    "bounded_generic_gradient_x(D)"
                ),
            ),
            "D_y": (
                (
                    "y component of the generic "
                    "bounded thickness gradient"
                ),
                (
                    "bounded_generic_gradient_y(D)"
                ),
            ),
            "grad_D_magnitude": (
                (
                    "magnitude of the bounded "
                    "thickness gradient"
                ),
                (
                    "sqrt(D_x**2 + D_y**2)"
                ),
            ),
            "theta_x": (
                (
                    "x component of the fixed-trace "
                    "bounded theta gradient"
                ),
                (
                    "bounded_trace_gradient_x("
                    "theta, C_theta)"
                ),
            ),
            "theta_y": (
                (
                    "y component of the fixed-trace "
                    "bounded theta gradient"
                ),
                (
                    "bounded_trace_gradient_y("
                    "theta, C_theta)"
                ),
            ),
            "grad_theta_magnitude": (
                (
                    "magnitude of the fixed-trace "
                    "bounded theta gradient"
                ),
                (
                    "sqrt(theta_x**2 "
                    "+ theta_y**2)"
                ),
            ),
            "material_pv_tendency": (
                (
                    "diagnosed material "
                    "PV tendency"
                ),
                (
                    "q_t + u_c * q_x "
                    "+ v_c * q_y"
                ),
            ),
            "pv_budget_residual": (
                (
                    "diagnosed PV-budget "
                    "residual"
                ),
                (
                    "material_pv_tendency "
                    "- pv_source"
                ),
            ),
        }

        for (
            name,
            metadata,
        ) in spatial_metadata.items():

            long_name, formula = (
                metadata
            )

            units = (
                "radian"
                if name
                == "misalignment_angle"
                else "1"
            )

            _metadata(
                spatial_variables[
                    name
                ],
                long_name,
                formula,
                units,
            )


        # =============================================================
        # Scalar diagnostic metadata
        # =============================================================

        scalar_long_names = {
            "signed_jacobian_rms": (
                "RMS signed thickness-buoyancy Jacobian"
            ),
            "vorticity_rms": (
                "RMS relative vorticity"
            ),
            "vorticity_max_abs": (
                "maximum absolute relative vorticity"
            ),
            "enstrophy": (
                "domain-integrated relative enstrophy"
            ),
            "circulation_positive": (
                "domain-integrated positive relative circulation"
            ),
            "circulation_negative": (
                "domain-integrated negative relative circulation"
            ),
            "circulation_net": (
                "net domain-integrated relative circulation"
            ),
            "pv_source_rms": (
                "RMS theoretical PV source"
            ),
            "material_pv_tendency_rms": (
                "RMS diagnosed material PV tendency"
            ),
            "pv_budget_residual_rms": (
                "RMS diagnosed PV-budget residual"
            ),
            "energy_kinetic": (
                "frozen-design kinetic energy contribution"
            ),
            "energy_thermal": (
                (
                    "frozen-design thermal/potential "
                    "energy contribution"
                )
            ),
            "energy_total": (
                "frozen-design total energy diagnostic"
            ),
        }

        for (
            name,
            long_name,
        ) in scalar_long_names.items():

            scalar_variables[
                name
            ].long_name = (
                long_name
            )

            scalar_variables[
                name
            ].units = (
                "1"
            )


        # -------------------------------------------------------------
        # Exact energy definitions.
        # -------------------------------------------------------------

        scalar_variables[
            "energy_kinetic"
        ].formula = (
            "0.5 * sum("
            "epsilon * D * "
            "(u_c**2 + v_c**2)"
            ") * dx * dy"
        )

        scalar_variables[
            "energy_thermal"
        ].formula = (
            "0.5 * sum("
            "gamma**2 * D**2"
            ") * dx * dy"
        )

        scalar_variables[
            "energy_total"
        ].formula = (
            "energy_kinetic "
            "+ energy_thermal"
        )


        # =============================================================
        # Global metadata
        # =============================================================

        dataset.Conventions = (
            "CF-1.10"
        )

        dataset.title = (
            "Bounded solid-wall flat-bottom "
            "Thermal Rotating Shallow Water model"
        )

        dataset.model = (
            "two-dimensional single-layer "
            "flat-bottom TRSW"
        )

        dataset.grid = (
            "bounded Arakawa C-grid"
        )

        dataset.time_integrator = (
            "classical four-stage RK4"
        )

        dataset.internal_array_order = (
            "scalar:(x,y,time); "
            "u:(x_u,y,time); "
            "v:(x,y_v,time)"
        )

        dataset.netcdf_field_order = (
            "scalar:(time,y,x); "
            "u:(time,y,x_u); "
            "v:(time,y_v,x)"
        )

        dataset.wall_conditions = (
            "n dot u = 0; "
            "n cross grad(theta) = 0"
        )

        dataset.velocity_boundary_treatment = (
            "wall-normal velocity values and tendencies "
            "are constrained exactly to zero at every "
            "RK4 stage"
        )

        dataset.thermal_boundary_treatment = (
            "one immutable connected geometric trace; "
            "no projection of cell-centred gamma"
        )

        dataset.thermal_trace_interpretation = (
            "C_theta and C_gamma are geometric boundary "
            "traces used by wall-aware scalar stencils"
        )

        dataset.normal_gradient_interpretation = (
            "zero wall-normal velocity does not imply "
            "zero normal thermal-pressure or buoyancy "
            "gradient"
        )

        dataset.gradient_contract = (
            "D uses generic bounded derivatives; "
            "theta uses fixed connected C_theta "
            "trace derivatives"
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
            "total_vorticity = "
            "f0 + epsilon * zeta"
        )

        dataset.pv_definition = (
            "q = "
            "(f0 + epsilon * zeta) / D"
        )

        dataset.jacobian_definition = (
            "J(D,theta) = "
            "D_x * theta_y "
            "- D_y * theta_x"
        )

        dataset.pv_source_definition = (
            "pv_source = "
            "J(D,theta) / (2 * D)"
        )

        dataset.pv_budget_residual_definition = (
            "pv_budget_residual = "
            "material_pv_tendency "
            "- pv_source"
        )

        dataset.energy_definition = (
            "E = 0.5 * integral["
            "epsilon * D * "
            "(u_c**2 + v_c**2) "
            "+ gamma**2 * D**2"
            "] dA"
        )

        dataset.energy_kinetic_definition = (
            "E_K = 0.5 * integral["
            "epsilon * D * "
            "(u_c**2 + v_c**2)"
            "] dA"
        )

        dataset.energy_thermal_definition = (
            "E_T = 0.5 * integral["
            "gamma**2 * D**2"
            "] dA"
        )

        dataset.energy_status = (
            "diagnostic only; exact discrete "
            "conservation is not assumed"
        )

        dataset.spatial_wrapping = (
            "none"
        )


        # =============================================================
        # Scalar model parameters
        # =============================================================

        # =============================================================
        # Frozen experiment identity and run contract
        # =============================================================

        text_attributes = {
            "case_id": p.case_id,
            "surface_mode": p.surface_mode,
            "buoyancy_mode": p.buoyancy_mode,
            "filament_active": str(bool(p.filament_active)),
            "filament_delta_n": (
                "not_applicable"
                if p.filament_delta_n is None
                else format(float(p.filament_delta_n), ".17g")
            ),
            "overwrite_requested": str(bool(p.overwrite)),
        }
        dataset.setncatts(text_attributes)

        frozen_attributes = {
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
            "nx": p.nx,
            "ny": p.ny,
            "epsilon": p.epsilon,
            "Fr": p.Fr,
            "f0": p.f0,
            "D_ref": p.D_ref,
            "dt": p.dt,
            "t_end": p.t_end,
            "n_steps": p.n_steps,
            "save_every": p.save_every,
            "dt_save": p.dt_save,
            "n_saved_records": p.n_saved_records,
            "tau_tail": p.tau_tail,
            "boundary_tail_max": p.boundary_tail_max,
            "C_theta": p.C_theta,
            "C_gamma": p.C_gamma,
        }
        dataset.setncatts(frozen_attributes)

        scalar_attributes = (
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
            (
                "dx",
                p.dx,
            ),
            (
                "dy",
                p.dy,
            ),
            (
                "saved_time_interval",
                record_dt,
            ),
        )

        for (
            name,
            value,
        ) in scalar_attributes:

            dataset.setncattr(
                name,
                float(
                    value
                ),
            )


        # =============================================================
        # Pass 1:
        #
        # instantaneous diagnostics,
        # bounded gradients,
        # scalar metrics,
        # frozen-design energy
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
            # Save state-local spatial diagnostics.
            #
            # Internal:
            #
            #     (x, y)
            #
            # NetCDF:
            #
            #     (y, x)
            # ---------------------------------------------------------

            for name in STATE_LOCAL_DIAGNOSTICS:

                field_yx = (
                    _xy_to_yx(
                        diagnostics[
                            name
                        ]
                    )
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
                    ] = (
                        field_yx
                    )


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
                ] = (
                    value
                )


            # ---------------------------------------------------------
            # Frozen-design energy.
            # ---------------------------------------------------------

            energy = (
                dg.energy_components(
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
                    diagnostics[
                        "D"
                    ],
                    p.gamma[
                        :,
                        :,
                        ts,
                    ],
                )
            )

            for (
                name,
                value,
            ) in energy.items():

                scalar_variables[
                    name
                ][
                    ts
                ] = (
                    value
                )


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
            # NetCDF q ordering is
            #
            #     (time, y, x).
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
            # Convert back to internal scalar ordering.
            #
            # NetCDF:
            #
            #     (y, x)
            #
            # Internal:
            #
            #     (x, y)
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
            # Save spatial PV-budget fields.
            # ---------------------------------------------------------

            spatial_variables[
                "material_pv_tendency"
            ][
                ts
            ] = (
                _xy_to_yx(
                    material_tendency
                )
            )

            spatial_variables[
                "pv_budget_residual"
            ][
                ts
            ] = (
                _xy_to_yx(
                    residual
                )
            )


            # ---------------------------------------------------------
            # Save scalar PV-budget metrics.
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
        "Saved solid-wall TRSW output to",
        filename,
    )

