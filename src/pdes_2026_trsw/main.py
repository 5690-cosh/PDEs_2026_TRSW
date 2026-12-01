import numpy as np

import parameters as p
from initializer import init
from trsw_rk4 import rk4
from saver import data_saver


def diagnostics(ts):

    D = p.D_ref + p.xi[:, :, ts]

    theta_rho = (
        p.Fr * p.gamma[:, :, ts]
    ) ** 2

    mass = (
        np.sum(D)
        * p.dx
        * p.dy
    )

    max_velocity = max(
        np.max(np.abs(p.u[:, :, ts])),
        np.max(np.abs(p.v[:, :, ts])),
    )

    print(
        f"step={ts:6d} "
        f"time={p.t[ts]:10.5f} "
        f"mass={mass:.12e} "
        f"Dmin={np.min(D):.6e} "
        f"Dmax={np.max(D):.6e} "
        f"|U|max={max_velocity:.6e} "
        f"theta_min={np.min(theta_rho):.6e} "
        f"theta_max={np.max(theta_rho):.6e}"
    )


def main():

    print("==============================================")
    print("2D Thermal Rotating Shallow Water Model")
    print("Periodic Arakawa C-grid / RK4")
    print("==============================================")

    print()
    print("Grid:")
    print("nx =", p.nx)
    print("ny =", p.ny)
    print("dx =", p.dx)
    print("dy =", p.dy)

    print()
    print("Parameters:")
    print("epsilon =", p.epsilon)
    print("Fr =", p.Fr)
    print("f0 =", p.f0)
    print("D_ref =", p.D_ref)
    print("dt =", p.dt)

    print()
    print("Initialising...")

    init()

    diagnostics(0)

    print()
    print("Starting RK4 integration...")

    for ts in range(p.nt - 1):

        rk4(ts)

        if (
            (ts + 1) % 100 == 0
            or ts + 1 == p.nt - 1
        ):
            diagnostics(ts + 1)

    print()
    print("Integration complete.")
    print("Saving data...")

    data_saver()

    print("Finished.")


if __name__ == "__main__":
    main()