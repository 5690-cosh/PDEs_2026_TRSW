"""Faithful Python translation of main.f95.

This file preserves the original Fortran program flow as closely as practical.
It uses the combined parameters.py translation for both the original `params`
and `model_vars` modules.
"""

import parameters as p
from swe_rk4 import rk4
from saver import data_saver

from initializer import init


def main():
    """Run the shallow-water model following the control flow of main.f95."""

    print("Loaded Parameters and Variables ...")

    init()
    print("Data initialized! Starting Calculations! ...")

    # Fortran:
    #   do i = 2, nt
    #       call rk4(i-1)
    #
    # Python range excludes its upper endpoint, hence nt + 1.
    # i deliberately retains its Fortran 1-based value because rk4() currently
    # preserves the original Fortran timestep convention.
    for i in range(2, p.nt + 1):
        rk4(i - 1)
        print(
            "Calculations done for timestep t = ",
            i - 1,
            " of ",
            p.nt - 1,
            sep="",
        )

    print("All Calculations done! Saving data! ...")
    data_saver()
    print("All data saved successfully! Exiting ...")


if __name__ == "__main__":
    main()
