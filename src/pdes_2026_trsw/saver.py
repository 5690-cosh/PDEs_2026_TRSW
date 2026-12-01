import numpy as np
from netCDF4 import Dataset
import parameters as p


def data_saver():

    nc = Dataset(
        p.fname,
        mode="w",
        format="NETCDF4",
    )

    try:

        # ================================================================
        # Dimensions
        # ================================================================

        nc.createDimension("x", p.nx)
        nc.createDimension("y", p.ny)
        nc.createDimension("time", p.nt)

        # ================================================================
        # Coordinates
        # ================================================================

        x_var = nc.createVariable(
            "x",
            np.float64,
            ("x",),
        )

        y_var = nc.createVariable(
            "y",
            np.float64,
            ("y",),
        )

        xu_var = nc.createVariable(
            "x_u",
            np.float64,
            ("x",),
        )

        yv_var = nc.createVariable(
            "y_v",
            np.float64,
            ("y",),
        )

        t_var = nc.createVariable(
            "time",
            np.float64,
            ("time",),
        )

        x_var[:] = p.x
        y_var[:] = p.y
        xu_var[:] = p.xu
        yv_var[:] = p.yv
        t_var[:] = p.t

        # ================================================================
        # Prognostic variables
        # ================================================================

        u_var = nc.createVariable(
            "u",
            np.float64,
            ("time", "y", "x"),
        )

        v_var = nc.createVariable(
            "v",
            np.float64,
            ("time", "y", "x"),
        )

        xi_var = nc.createVariable(
            "xi",
            np.float64,
            ("time", "y", "x"),
        )

        gamma_var = nc.createVariable(
            "gamma",
            np.float64,
            ("time", "y", "x"),
        )

        # ================================================================
        # Diagnostic variables
        # ================================================================

        D_var = nc.createVariable(
            "D",
            np.float64,
            ("time", "y", "x"),
        )

        theta_rho_var = nc.createVariable(
            "theta_rho",
            np.float64,
            ("time", "y", "x"),
        )

        rho_var = nc.createVariable(
            "rho",
            np.float64,
            ("time", "y", "x"),
        )

        # ================================================================
        # Metadata
        # ================================================================

        u_var.long_name = "x velocity at C-grid u faces"
        v_var.long_name = "y velocity at C-grid v faces"

        xi_var.long_name = "free-surface displacement"

        gamma_var.long_name = (
            "TRSW square-root scaled buoyancy"
        )

        D_var.long_name = "active-layer thickness"

        theta_rho_var.long_name = (
            "relative density contrast"
        )

        rho_var.long_name = "active-layer density"

        nc.setncattr("epsilon", p.epsilon)
        nc.setncattr("Froude_number", p.Fr)
        nc.setncattr("f_plane", p.f0)
        nc.setncattr("D_ref", p.D_ref)
        nc.setncattr("rho_ref", p.rho_ref)

        # ================================================================
        # Write prognostic fields
        #
        # In memory:
        #     (x, y, time)
        #
        # NetCDF:
        #     (time, y, x)
        # ================================================================

        u_var[:] = np.transpose(
            p.u,
            (2, 1, 0),
        )

        v_var[:] = np.transpose(
            p.v,
            (2, 1, 0),
        )

        xi_var[:] = np.transpose(
            p.xi,
            (2, 1, 0),
        )

        gamma_var[:] = np.transpose(
            p.gamma,
            (2, 1, 0),
        )

        # ================================================================
        # Diagnostics
        # ================================================================

        D = p.D_ref + p.xi

        theta_rho = (
            p.Fr * p.gamma
        ) ** 2

        rho = (
            p.rho_ref
            * (1.0 - theta_rho)
        )

        D_var[:] = np.transpose(
            D,
            (2, 1, 0),
        )

        theta_rho_var[:] = np.transpose(
            theta_rho,
            (2, 1, 0),
        )

        rho_var[:] = np.transpose(
            rho,
            (2, 1, 0),
        )

    finally:

        nc.close()

    print(
        "Saved TRSW output to",
        p.fname,
    )