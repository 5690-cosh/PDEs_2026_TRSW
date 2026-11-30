"""Entry point for the vectorized NumPy shallow-water model."""

import parameters as p
from initializer import init
from swe_rk4 import rk4
from saver import data_saver


def main():
    print("Loaded Parameters and Variables ...")
    init()
    print("Data initialized! Starting Calculations! ...")

    for ts in range(p.nt - 1):
        rk4(ts)
        print(f"Calculations done for timestep t = {ts + 1} of {p.nt - 1}")

    print("All Calculations done! Saving data! ...")
    data_saver()
    print("All data saved successfully! Exiting ...")


if __name__ == "__main__":
    main()
