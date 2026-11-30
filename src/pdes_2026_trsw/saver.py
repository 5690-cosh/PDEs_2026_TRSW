"""NumPy/netCDF4 translation of saver.f95."""

import numpy as np
from netCDF4 import Dataset
import parameters as p

X_NAME = "X Distance"
Y_NAME = "Y Distance"
T_NAME = "T Time"
U_NAME = "U_Velocity"
V_NAME = "V_Velocity"
H_NAME = "H_Level"
F_NAME = "F_Coriolis"


def data_saver():
    """Write the complete model history using Fortran-compatible dimensions."""
    print("All data defined in script!")

    # mode='x' corresponds to NF90_NOCLOBBER.
    with Dataset(p.fname, mode="x", format="NETCDF3_64BIT_OFFSET") as nc:
        nc.createDimension(X_NAME, p.nx)
        nc.createDimension(Y_NAME, p.ny)
        nc.createDimension(T_NAME, p.nt)

        x_var = nc.createVariable(X_NAME, np.float64, (X_NAME,))
        y_var = nc.createVariable(Y_NAME, np.float64, (Y_NAME,))
        t_var = nc.createVariable(T_NAME, np.float64, (T_NAME,))
        x_var.units = "meters_east"
        y_var.units = "meters_north"
        t_var.units = "seconds_forward"
        print("Units Placed!")

        # netCDF-Fortran reverses dimension IDs in the on-disk C representation.
        dims3 = (T_NAME, Y_NAME, X_NAME)
        dims2 = (Y_NAME, X_NAME)
        u_var = nc.createVariable(U_NAME, np.float64, dims3)
        v_var = nc.createVariable(V_NAME, np.float64, dims3)
        h_var = nc.createVariable(H_NAME, np.float64, dims3)
        f_var = nc.createVariable(F_NAME, np.float64, dims2)
        print("Data variables created!")

        u_var.units = "m/s"
        v_var.units = "m/s"
        h_var.units = "m"
        f_var.units = "1/s"
        print("Data variable Units Placed!")

        x_var[:] = p.x
        print("X variable placed")
        y_var[:] = p.y
        print("Y variable placed")
        t_var[:] = p.t
        print("T variable placed")

        u_var[:] = np.transpose(p.u, (2, 1, 0))
        print("u variable placed")
        v_var[:] = np.transpose(p.v, (2, 1, 0))
        print("v variable placed")
        h_var[:] = np.transpose(p.h, (2, 1, 0))
        print("h variable placed")
        f_var[:] = p.f.T
        print("f variable placed")
