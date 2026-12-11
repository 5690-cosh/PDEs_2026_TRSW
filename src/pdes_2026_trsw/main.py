"""
Main driver for the bounded solid-wall TRSW model.

The model uses

    - a bounded Arakawa C-grid,
    - prognostic variables (u, v, xi, gamma),
    - classical four-stage RK4,
    - exact wall-normal impermeability,
    - conservative shared thickness fluxes,
    - one fixed connected geometric thermal trace,
    - no stagewise projection of cell-centred gamma,
    - bounded vorticity and PV diagnostics.

The main driver performs

    1. initialization,
    2. RK4 integration,
    3. periodic console diagnostics,
    4. final NetCDF output.

The console diagnostics monitor quantities that are useful for detecting
violations of the frozen implementation contract without changing the
physical model.
"""

import numpy as np

import parameters as p

from initializer import init
from trsw_rk4 import rk4
from saver import data_saver

import diagnostics as dg


# =====================================================================
# Integral and boundary diagnostics
# =====================================================================


def total_mass(
    D,
):
    """
    Return the discrete domain-integrated active-layer thickness.

    For the conservative shared-face flux discretization with exact
    zero wall-normal flux, this quantity should remain constant to
    floating-point roundoff.
    """

    D = np.asarray(
        D,
        dtype=float,
    )

    return float(
        np.sum(
            D
        )
        * p.dx
        * p.dy
    )


def wall_normal_velocity_error(
    u,
    v,
):
    """
    Return the maximum absolute wall-normal velocity.

    West/east:
        u = 0

    South/north:
        v = 0

    The expected value is exactly zero.
    """

    u = np.asarray(
        u,
        dtype=float,
    )

    v = np.asarray(
        v,
        dtype=float,
    )

    west_error = float(
        np.max(
            np.abs(
                u[
                    0,
                    :,
                ]
            )
        )
    )

    east_error = float(
        np.max(
            np.abs(
                u[
                    -1,
                    :,
                ]
            )
        )
    )

    south_error = float(
        np.max(
            np.abs(
                v[
                    :,
                    0,
                ]
            )
        )
    )

    north_error = float(
        np.max(
            np.abs(
                v[
                    :,
                    -1,
                ]
            )
        )
    )

    return max(
        west_error,
        east_error,
        south_error,
        north_error,
    )


def admissibility_summary(
    D,
    gamma,
    theta_rho,
):
    """
    Return basic admissibility information for one model state.

    The frozen baseline requires

        D > 0

        gamma >= 0

        0 <= theta_rho < 1

    together with finite prognostic and diagnostic fields.
    """

    D = np.asarray(
        D,
        dtype=float,
    )

    gamma = np.asarray(
        gamma,
        dtype=float,
    )

    theta_rho = np.asarray(
        theta_rho,
        dtype=float,
    )

    finite = bool(
        np.all(
            np.isfinite(
                D
            )
        )
        and np.all(
            np.isfinite(
                gamma
            )
        )
        and np.all(
            np.isfinite(
                theta_rho
            )
        )
    )

    admissible = bool(
        finite
        and np.all(
            D > 0.0
        )
        and np.all(
            gamma >= 0.0
        )
        and np.all(
            theta_rho >= 0.0
        )
        and np.all(
            theta_rho < 1.0
        )
    )

    return {
        "finite": finite,
        "admissible": admissible,
        "D_min": float(
            np.min(
                D
            )
        ),
        "D_max": float(
            np.max(
                D
            )
        ),
        "gamma_min": float(
            np.min(
                gamma
            )
        ),
        "gamma_max": float(
            np.max(
                gamma
            )
        ),
        "theta_rho_min": float(
            np.min(
                theta_rho
            )
        ),
        "theta_rho_max": float(
            np.max(
                theta_rho
            )
        ),
    }


# =====================================================================
# Console diagnostics
# =====================================================================


def console_summary(
    ts,
    reference_mass=None,
):
    """
    Print a concise diagnostic summary for history index `ts`.

    Parameters
    ----------
    ts
        History index.

    reference_mass
        Optional initial mass.

        If supplied, the absolute and relative mass drift are reported.

    Returns
    -------
    summary
        Dictionary containing the principal monitored quantities.
    """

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

    mass = (
        total_mass(
            diagnostics[
                "D"
            ]
        )
    )

    wall_error = (
        wall_normal_velocity_error(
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

    admissibility = (
        admissibility_summary(
            diagnostics[
                "D"
            ],
            p.gamma[
                :,
                :,
                ts,
            ],
            diagnostics[
                "theta_rho"
            ],
        )
    )


    # -----------------------------------------------------------------
    # Mass drift.
    # -----------------------------------------------------------------

    if reference_mass is None:

        mass_drift = np.nan
        relative_mass_drift = np.nan

    else:

        mass_drift = (
            mass
            - reference_mass
        )

        if reference_mass != 0.0:

            relative_mass_drift = (
                mass_drift
                / reference_mass
            )

        else:

            relative_mass_drift = np.nan


    # -----------------------------------------------------------------
    # Assemble summary.
    # -----------------------------------------------------------------

    summary = {
        "step": int(
            ts
        ),
        "time": float(
            p.t[
                ts
            ]
        ),
        "mass": mass,
        "mass_drift": float(
            mass_drift
        ),
        "relative_mass_drift": float(
            relative_mass_drift
        ),
        "wall_normal_velocity_error": wall_error,
        "D_min": admissibility[
            "D_min"
        ],
        "D_max": admissibility[
            "D_max"
        ],
        "gamma_min": admissibility[
            "gamma_min"
        ],
        "gamma_max": admissibility[
            "gamma_max"
        ],
        "theta_rho_min": admissibility[
            "theta_rho_min"
        ],
        "theta_rho_max": admissibility[
            "theta_rho_max"
        ],
        "finite": admissibility[
            "finite"
        ],
        "admissible": admissibility[
            "admissible"
        ],
        "signed_jacobian_rms": metrics[
            "signed_jacobian_rms"
        ],
        "vorticity_rms": metrics[
            "vorticity_rms"
        ],
        "vorticity_max_abs": metrics[
            "vorticity_max_abs"
        ],
        "enstrophy": metrics[
            "enstrophy"
        ],
        "pv_source_rms": metrics[
            "pv_source_rms"
        ],
    }


    # -----------------------------------------------------------------
    # Console output.
    # -----------------------------------------------------------------

    print(
        f"step={summary['step']:6d} "
        f"t={summary['time']:10.5f} "
        f"mass={summary['mass']:.12e} "
        f"D=["
        f"{summary['D_min']:.6e}, "
        f"{summary['D_max']:.6e}"
        f"] "
        f"gamma=["
        f"{summary['gamma_min']:.6e}, "
        f"{summary['gamma_max']:.6e}"
        f"] "
        f"theta_rho=["
        f"{summary['theta_rho_min']:.6e}, "
        f"{summary['theta_rho_max']:.6e}"
        f"] "
        f"wall={summary['wall_normal_velocity_error']:.3e} "
        f"J_rms={summary['signed_jacobian_rms']:.6e} "
        f"zeta_rms={summary['vorticity_rms']:.6e}"
    )

    if reference_mass is not None:

        print(
            "    "
            f"mass_drift={summary['mass_drift']:.6e} "
            f"relative_mass_drift="
            f"{summary['relative_mass_drift']:.6e}"
        )

    if not summary[
        "finite"
    ]:

        print(
            "    WARNING: "
            "non-finite state detected."
        )

    if not summary[
        "admissible"
    ]:

        print(
            "    WARNING: "
            "state violates the model admissibility conditions."
        )

    if summary[
        "wall_normal_velocity_error"
    ] != 0.0:

        print(
            "    WARNING: "
            "exact impermeability has been violated."
        )

    return summary


# =====================================================================
# Main model driver
# =====================================================================


def main():
    """
    Initialize, integrate, diagnose, and save the solid-wall TRSW model.
    """

    print(
        "------------------------------------------------------------"
    )

    print(
        "Solid-wall Thermal Rotating Shallow-Water model"
    )

    print(
        "Bounded Arakawa C-grid"
    )

    print(
        "Classical four-stage RK4"
    )

    print(
        "------------------------------------------------------------"
    )

    print(
        f"nx = {p.nx}"
    )

    print(
        f"ny = {p.ny}"
    )

    print(
        f"dx = {p.dx:.8e}"
    )

    print(
        f"dy = {p.dy:.8e}"
    )

    print(
        f"dt = {p.dt:.8e}"
    )

    print(
        f"nt = {p.nt}"
    )

    print(
        f"epsilon = {p.epsilon:.8e}"
    )

    print(
        f"Fr = {p.Fr:.8e}"
    )

    print(
        f"f0 = {p.f0:.8e}"
    )

    print(
        f"D_ref = {p.D_ref:.8e}"
    )

    print(
        f"C_theta = {p.C_theta:.8e}"
    )

    print(
        f"C_gamma = {p.C_gamma:.8e}"
    )

    print(
        "------------------------------------------------------------"
    )


    # -----------------------------------------------------------------
    # Initial conditions.
    # -----------------------------------------------------------------

    init()


    # -----------------------------------------------------------------
    # Initial mass.
    # -----------------------------------------------------------------

    initial_D = (
        p.D_ref
        + p.xi[
            :,
            :,
            0,
        ]
    )

    reference_mass = (
        total_mass(
            initial_D
        )
    )


    # -----------------------------------------------------------------
    # Initial diagnostic summary.
    # -----------------------------------------------------------------

    console_summary(
        0,
        reference_mass=reference_mass,
    )


    # -----------------------------------------------------------------
    # Time integration.
    # -----------------------------------------------------------------

    current_state = (
        p.u[:, :, 0].copy(),
        p.v[:, :, 0].copy(),
        p.xi[:, :, 0].copy(),
        p.gamma[:, :, 0].copy(),
    )
    saved_record = 0

    for step in range(p.n_steps):
        current_state = rk4(
            *current_state, dt=p.dt, step=step
        )
        completed_step = step + 1

        if completed_step % p.save_every == 0:
            saved_record += 1
            if saved_record >= p.n_saved_records:
                raise RuntimeError(
                    "Retained-state index exceeded allocated history."
                )
            p.u[:, :, saved_record] = current_state[0]
            p.v[:, :, saved_record] = current_state[1]
            p.xi[:, :, saved_record] = current_state[2]
            p.gamma[:, :, saved_record] = current_state[3]

        if (
            completed_step % p.terminal_diagnostic_interval == 0
            or completed_step == p.n_steps
        ):
            if completed_step % p.save_every != 0:
                raise RuntimeError(
                    "Runtime diagnostics must coincide with retained states."
                )
            summary = console_summary(
                saved_record, reference_mass=reference_mass
            )
            if not summary["finite"]:
                raise FloatingPointError(
                    "The model state became non-finite."
                )
            if not summary["admissible"]:
                raise FloatingPointError(
                    "The model state violated the admissibility conditions."
                )
            if summary["wall_normal_velocity_error"] != 0.0:
                raise FloatingPointError(
                    "Exact wall-normal impermeability was violated."
                )

    if saved_record != p.n_saved_records - 1:
        raise RuntimeError(
            "Wrong number of retained states: "
            f"expected {p.n_saved_records}, got {saved_record + 1}."
        )

    # -----------------------------------------------------------------
    # Final mass report.
    # -----------------------------------------------------------------

    final_D = (
        p.D_ref
        + p.xi[
            :,
            :,
            -1,
        ]
    )

    final_mass = (
        total_mass(
            final_D
        )
    )

    absolute_mass_drift = (
        final_mass
        - reference_mass
    )

    relative_mass_drift = (
        absolute_mass_drift
        / reference_mass
    )

    print(
        "------------------------------------------------------------"
    )

    print(
        "Integration complete."
    )

    print(
        f"Initial mass = {reference_mass:.16e}"
    )

    print(
        f"Final mass   = {final_mass:.16e}"
    )

    print(
        f"Mass drift   = {absolute_mass_drift:.16e}"
    )

    print(
        f"Relative mass drift = {relative_mass_drift:.16e}"
    )

    print(
        "------------------------------------------------------------"
    )


    # -----------------------------------------------------------------
    # Save prognostic histories and diagnostics.
    # -----------------------------------------------------------------

    data_saver(mode = "prognostic")


    print(
        "------------------------------------------------------------"
    )

    print(
        f"Output written to: {p.fname}"
    )

    print(
        "------------------------------------------------------------"
    )


# =====================================================================
# Script entry point
# =====================================================================


if __name__ == "__main__":

    main()


