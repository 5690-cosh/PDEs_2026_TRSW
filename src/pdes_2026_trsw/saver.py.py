"""Faithful Python translation of saver.f95.

This first-pass translation preserves the role and data layout of the Fortran
NetCDF writer as closely as practical. The original Fortran `params` and `model_vars` modules are represented by
the combined translated module `parameters.py`.

Requires the netCDF4 Python package.
"""

import numpy as np
from netCDF4 import Dataset

import parameters as p


# Number of dimensions for large variables
NDIMS3 = 3
NDIMS2 = 2

# Dimension names
X_NAME = "X Distance"
Y_NAME = "Y Distance"
T_NAME = "T Time"

# Variable names
U_NAME = "U_Velocity"
V_NAME = "V_Velocity"
H_NAME = "H_Level"
F_NAME = "F_Coriolis"

# Attribute and unit strings
UNITS = "units"
U_UNITS = "m/s"
V_UNITS = "m/s"
H_UNITS = "m"
F_UNITS = "1/s"
X_UNITS = "meters_east"
Y_UNITS = "meters_north"
T_UNITS = "seconds_forward"


def data_saver():
    """Write the model state to a NetCDF file, following saver.f95."""

    print("All data defined in script!")

    # Fortran uses NF90_NOCLOBBER | NF90_64BIT_OFFSET.
    # mode='x' preserves NOCLOBBER semantics: fail if the file exists.
    # format='NETCDF3_64BIT_OFFSET' corresponds to the 64-bit-offset format.
    nc = Dataset(p.fname, mode="x", format="NETCDF3_64BIT_OFFSET")

    try:
        # Define dimensions.
        nc.createDimension(X_NAME, p.nx)
        nc.createDimension(Y_NAME, p.ny)
        nc.createDimension(T_NAME, p.nt)

        # Create dimension variables.
        x_var = nc.createVariable(X_NAME, np.float64, (X_NAME,))
        y_var = nc.createVariable(Y_NAME, np.float64, (Y_NAME,))
        t_var = nc.createVariable(T_NAME, np.float64, (T_NAME,))

        # Set attributes for the dimension variables.
        x_var.setncattr(UNITS, X_UNITS)
        y_var.setncattr(UNITS, Y_UNITS)
        t_var.setncattr(UNITS, T_UNITS)

        print("Units Placed!")

        # Fortran dimension-ID arrays:
        #   dimids3 = (/ x_dimid, y_dimid, t_dimid /)
        #   dimids2 = (/ x_dimid, y_dimid /)
        # netCDF-Fortran reverses these dimensions in the on-disk C order.
        # Use (T,Y,X)/(Y,X) and transpose data to reproduce that file layout.
        dimids3 = (T_NAME, Y_NAME, X_NAME)
        dimids2 = (Y_NAME, X_NAME)

        # Create data variables.
        u_var = nc.createVariable(U_NAME, np.float64, dimids3)
        v_var = nc.createVariable(V_NAME, np.float64, dimids3)
        h_var = nc.createVariable(H_NAME, np.float64, dimids3)
        f_var = nc.createVariable(F_NAME, np.float64, dimids2)

        print("Data variables created!")

        # Set attributes for the data variables.
        u_var.setncattr(UNITS, U_UNITS)
        v_var.setncattr(UNITS, V_UNITS)
        h_var.setncattr(UNITS, H_UNITS)
        f_var.setncattr(UNITS, F_UNITS)

        print("Data variable Units Placed!")

        # netCDF4-Python does not require an explicit equivalent of
        # nf90_enddef here. Data can now be written directly.

        # Write dimension variables.
        x_var[:] = p.x
        print("X variable placed")

        y_var[:] = p.y
        print("Y variable placed")

        t_var[:] = p.t
        print("T variable placed")

        # Write model variables.
        u_var[:, :, :] = np.transpose(p.u, (2, 1, 0))
        print("u variable placed")

        v_var[:, :, :] = np.transpose(p.v, (2, 1, 0))
        print("v variable placed")

        h_var[:, :, :] = np.transpose(p.h, (2, 1, 0))
        print("h variable placed")

        f_var[:, :] = np.transpose(p.f, (1, 0))
        print("f variable placed")

    finally:
        # Corresponds to nf90_close. The finally block also ensures that the
        # NetCDF file is closed if an error occurs while defining/writing it.
        nc.close()


def check(status):
    """Structural counterpart of the internal Fortran check subroutine.

    netCDF4-Python raises exceptions directly instead of returning NF90 status
    integers, so normal Python calls in data_saver() do not need to pass
    through this function. It is retained to mirror the Fortran structure.
    """
    if status not in (None, 0):
        raise RuntimeError(f"NetCDF operation failed with status {status}")
