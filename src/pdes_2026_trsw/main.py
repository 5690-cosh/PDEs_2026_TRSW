"""Run the complete solid-wall C-grid TRSW model and save NetCDF output."""

import numpy as np

import parameters as p

from initializer import init
from trsw_rk4 import rk4
from saver import data_saver

import diagnostics as dg


def console_summary(
    ts,
):
    """Print a compact diagnostic summary for one completed timestep."""

    local = (
        dg.instantaneous_diagnostics(
            p.u[:, :, ts],
            p.v[:, :, ts],
            p.xi[:, :, ts],
            p.gamma[:, :, ts],
        )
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


    # -------------------------------------------------------------
    # Total layer mass.
    #
    # For the closed basin with impermeable walls,
    #
    #     integral D dx dy
    #
    # should remain constant up to numerical roundoff and time-
    # integration error.
    # -------------------------------------------------------------

    mass = float(
        np.sum(
            local["D"]
        )
        * p.dx
        * p.dy
    )


    # -------------------------------------------------------------
    # Maximum velocity magnitude represented on the staggered grid.
    #
    # This is a simple component-wise monitoring quantity rather
    # than a cell-centred speed diagnostic.
    # -------------------------------------------------------------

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


    # -------------------------------------------------------------
    # Impermeability diagnostic.
    #
    # West/east:
    #
    #     u = 0
    #
    # South/north:
    #
    #     v = 0.
    #
    # This quantity should remain exactly zero.
    # -------------------------------------------------------------

    wall_error = max(
        float(
            np.max(
                np.abs(
                    p.u[
                        [0, -1],
                        :,
                        ts,
                    ]
                )
            )
        ),
        float(
            np.max(
                np.abs(
                    p.v[
                        :,
                        [0, -1],
                        ts,
                    ]
                )
            )
        ),
    )


    # -------------------------------------------------------------
    # Console output.
    # -------------------------------------------------------------

    print(
        f"step={ts:6d} "
        f"time={p.t[ts]:10.5f} "
        f"mass={mass:.12e} "
        f"Dmin={local['D'].min():.6e} "
        f"Dmax={local['D'].max():.6e} "
        f"|U|max={speed_max:.6e} "
        f"wall|un|max={wall_error:.3e} "
        f"J_rms="
        f"{metrics['signed_jacobian_rms']:.6e} "
        f"zeta_rms="
        f"{metrics['vorticity_rms']:.6e} "
        f"max|zeta|="
        f"{metrics['vorticity_max_abs']:.6e}"
    )


def main():
    """Initialize, integrate, diagnose, and save the solid-wall model."""

    # =============================================================
    # Model summary.
    # =============================================================

    print(
        "2D Thermal Rotating "
        "Shallow Water Model"
    )

    print(
        "Closed solid-wall basin / "
        "bounded Arakawa C-grid / "
        "classical RK4"
    )

    print(
        f"grid={p.nx}x{p.ny}, "
        f"dt={p.dt}, "
        f"nt={p.nt}, "
        f"epsilon={p.epsilon}, "
        f"Fr={p.Fr}"
    )


    # =============================================================
    # Initial conditions.
    # =============================================================

    init()


    # -------------------------------------------------------------
    # Initial diagnostic summary.
    # -------------------------------------------------------------

    console_summary(
        0
    )


    # =============================================================
    # Time integration.
    # =============================================================

    for ts in range(
        p.nt - 1
    ):

        rk4(
            ts
        )


        # ---------------------------------------------------------
        # Periodic console diagnostics.
        #
        # "Periodic" here means periodically in time only; it does
        # not refer to spatial boundary conditions.
        # ---------------------------------------------------------

        if (
            (
                ts + 1
            )
            % p.terminal_diagnostic_interval
            == 0
            or (
                ts + 1
                == p.nt - 1
            )
        ):

            console_summary(
                ts + 1
            )


    # =============================================================
    # Save prognostic and diagnostic output.
    # =============================================================

    data_saver()


if __name__ == "__main__":
    main()