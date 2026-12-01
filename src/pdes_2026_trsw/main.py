"""Run the complete periodic C-grid TRSW model and save NetCDF output."""
import numpy as np

from . import parameters as p
from .initializer import init
from .trsw_rk4 import rk4
from .saver import data_saver
from . import diagnostics as dg


def console_summary(ts):
    local = dg.instantaneous_diagnostics(
        p.u[:, :, ts],
        p.v[:, :, ts],
        p.xi[:, :, ts],
        p.gamma[:, :, ts],
    )

    metrics = dg.scalar_metrics(
        local["signed_jacobian"],
        local["relative_vorticity"],
        local["pv_source"],
    )

    mass = float(
        np.sum(local["D"])
        * p.dx
        * p.dy
    )

    speed_max = max(
        float(
            np.max(
                np.abs(
                    p.u[:, :, ts]
                )
            )
        ),
        float(
            np.max(
                np.abs(
                    p.v[:, :, ts]
                )
            )
        ),
    )

    print(
        f"step={ts:6d} "
        f"time={p.t[ts]:10.5f} "
        f"mass={mass:.12e} "
        f"Dmin={local['D'].min():.6e} "
        f"Dmax={local['D'].max():.6e} "
        f"|U|max={speed_max:.6e} "
        f"J_rms={metrics['signed_jacobian_rms']:.6e} "
        f"zeta_rms={metrics['vorticity_rms']:.6e} "
        f"max|zeta|={metrics['vorticity_max_abs']:.6e}"
    )

def main():
    print(
        "2D Thermal Rotating Shallow Water Model"
    )

    print(
        "Doubly periodic Arakawa C-grid / classical RK4"
    )

    print(
        f"grid={p.nx}x{p.ny}, "
        f"dt={p.dt}, "
        f"nt={p.nt}, "
        f"epsilon={p.epsilon}, "
        f"Fr={p.Fr}"
    )

    init()
    console_summary(0)

    for ts in range(
        p.nt - 1
    ):
        rk4(ts)

        if (
            (ts + 1) % 100 == 0
            or ts + 1 == p.nt - 1
        ):
            console_summary(
                ts + 1
            )

    data_saver()


if __name__ == "__main__":
    main()