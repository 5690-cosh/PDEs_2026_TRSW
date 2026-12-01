"""Visualisation utilities for the updated minimal periodic Ripa/TRSW model.

Works directly with ``thermal_swe_model.ThermalShallowWater2D`` from the
updated implementation. The main figure displays the interaction between the
total-thickness gradient and dimensionless buoyancy gradient together with the
resulting vorticity.

Example
-------
    from thermal_swe_model import ThermalShallowWater2D, periodic_mode
    from visualise import plot_gradient_interaction

    model = ThermalShallowWater2D(nx=128, ny=128, H0=10.0)
    eta0 = periodic_mode(model.X, model.Y, 0.30, 1, 0, model.lx, model.ly)
    theta0 = 1e-3 + periodic_mode(model.X, model.Y, 8e-5, 0, 1,
                                  model.lx, model.ly)
    model.set_initial_fields(eta0, theta_init=theta0)
    model.run(t_end=1.0)
    plot_gradient_interaction(model, save_path="gradient_interaction.png")
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def _check_model(model) -> None:
    required = (
        "X", "Y", "eta", "u", "v", "bottom", "H0", "time",
        "thickness", "theta", "density", "compute_diagnostics",
        "center_gradient", "u_to_center", "v_to_center",
    )
    missing = [name for name in required if not hasattr(model, name)]
    if missing:
        raise TypeError(
            "Model is missing attributes required by visualise.py: "
            + ", ".join(missing)
        )


def _extent(model):
    return (0.0, float(model.lx), 0.0, float(model.ly))


def _symmetric_limit(field: np.ndarray) -> float:
    finite = np.asarray(field)[np.isfinite(field)]
    if finite.size == 0:
        return 1.0
    value = float(np.max(np.abs(finite)))
    return value if value > 0.0 else 1.0


def _gradient_stride(model, target_arrows: int = 18) -> tuple[int, int]:
    return max(1, model.nx // target_arrows), max(1, model.ny // target_arrows)


def plot_gradient_interaction(
    model,
    *,
    save_path: Optional[str | Path] = None,
    show: bool = True,
    target_arrows: int = 18,
    figure_title: Optional[str] = None,
):
    """Plot the TRSW gradient interaction for the model's current state.

    Panels show free-surface displacement, dimensionless buoyancy, total
    thickness, J(h,theta), the normalized misalignment sin(alpha), and relative
    vorticity with velocity vectors.

    Parameters
    ----------
    model:
        Updated ``ThermalShallowWater2D`` instance.
    save_path:
        Optional PNG/PDF/SVG path. Parent directories are created if required.
    show:
        Call ``plt.show()`` when True.
    target_arrows:
        Approximate number of gradient/velocity arrows along each dimension.
    figure_title:
        Optional custom figure title.
    """
    _check_model(model)

    h = model.thickness()
    theta = model.theta()
    density = model.density()
    diagnostics = model.compute_diagnostics()
    jac = diagnostics["jacobian_h_theta"]
    sin_alpha = diagnostics["sin_alpha"]
    zeta_corner = diagnostics["zeta"]
    hx, hy = model.center_gradient(h)
    tx, ty = model.center_gradient(theta)
    uc, vc = model.u_to_center(model.u), model.v_to_center(model.v)

    # Vorticity is naturally at C-grid corners. Average four neighbouring
    # corners for a centre-located coloured panel, while retaining the true
    # corner diagnostic in the model itself.
    zeta_center = 0.25 * (
        zeta_corner
        + np.roll(zeta_corner, 1, axis=0)
        + np.roll(zeta_corner, 1, axis=1)
        + np.roll(np.roll(zeta_corner, 1, axis=0), 1, axis=1)
    )

    sx, sy = _gradient_stride(model, target_arrows)
    sl = np.s_[::sx, ::sy]
    X, Y = model.X, model.Y
    extent = _extent(model)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)

    title = figure_title or (
        "Buoyancy and total-thickness gradient interaction "
        f"(t = {model.time:.4g})"
    )
    fig.suptitle(title, fontsize=16)

    # (a) Free-surface displacement and grad h.  When bottom is non-flat,
    # plotting grad h rather than grad eta makes the actual research quantity
    # explicit.
    lim_eta = _symmetric_limit(model.eta)
    im = axes[0, 0].imshow(
        model.eta.T, origin="lower", extent=extent, aspect="auto",
        cmap="RdBu_r", vmin=-lim_eta, vmax=lim_eta,
    )
    axes[0, 0].quiver(X[sl], Y[sl], hx[sl], hy[sl], color="black")
    axes[0, 0].set_title(r"Free-surface displacement $\eta$ with $\nabla h$")
    fig.colorbar(im, ax=axes[0, 0], label=r"$\eta$")

    # (b) Dimensionless buoyancy and its gradient.
    im = axes[0, 1].imshow(
        theta.T, origin="lower", extent=extent, aspect="auto", cmap="viridis"
    )
    axes[0, 1].quiver(X[sl], Y[sl], tx[sl], ty[sl], color="white")
    axes[0, 1].set_title(r"Dimensionless buoyancy $\theta$ with $\nabla\theta$")
    fig.colorbar(im, ax=axes[0, 1], label=r"$\theta=(\rho_{ref}-\rho)/\rho_{ref}$")

    # (c) Total thickness.
    im = axes[0, 2].imshow(
        h.T, origin="lower", extent=extent, aspect="auto", cmap="cividis"
    )
    axes[0, 2].set_title(r"Total thickness $h=H_0+\eta-b$")
    fig.colorbar(im, ax=axes[0, 2], label=r"$h$")

    # (d) Physical gradient interaction.
    lim_j = _symmetric_limit(jac)
    im = axes[1, 0].imshow(
        jac.T, origin="lower", extent=extent, aspect="auto",
        cmap="RdBu_r", vmin=-lim_j, vmax=lim_j,
    )
    axes[1, 0].set_title(r"$J(h,\theta)=h_x\theta_y-h_y\theta_x$")
    fig.colorbar(im, ax=axes[1, 0], label=r"$J(h,\theta)$")

    # (e) Orientation-only diagnostic. Undefined locations remain masked.
    masked_sin = np.ma.masked_invalid(sin_alpha.T)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="0.75")
    im = axes[1, 1].imshow(
        masked_sin, origin="lower", extent=extent, aspect="auto",
        cmap=cmap, vmin=-1.0, vmax=1.0,
    )
    axes[1, 1].set_title(
        r"Misalignment $\sin\alpha=J/(|\nabla h||\nabla\theta|)$"
    )
    fig.colorbar(im, ax=axes[1, 1], label=r"$\sin\alpha$")

    # (f) Resulting circulation.
    lim_z = _symmetric_limit(zeta_center)
    im = axes[1, 2].imshow(
        zeta_center.T, origin="lower", extent=extent, aspect="auto",
        cmap="RdBu_r", vmin=-lim_z, vmax=lim_z,
    )
    axes[1, 2].quiver(X[sl], Y[sl], uc[sl], vc[sl], color="black")
    axes[1, 2].set_title(r"Relative vorticity $\zeta$ with velocity")
    fig.colorbar(im, ax=axes[1, 2], label=r"$\zeta$")

    for ax in axes.flat:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.text(
        0.5,
        0.005,
        (
            f"valid alignment fraction = "
            f"{diagnostics['valid_alignment_fraction']:.3f};  "
            f"weighted <|sin alpha|> = "
            f"{diagnostics['weighted_abs_sin_alpha']:.3f};  "
            f"RMS J = {diagnostics['rms_jacobian']:.3e};  "
            f"RMS zeta = {diagnostics['rms_zeta']:.3e};  "
            f"rho range = [{np.min(density):.6g}, {np.max(density):.6g}]"
        ),
        ha="center",
        fontsize=9,
    )

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    return fig, axes


def plot_diagnostic_history(
    model,
    *,
    save_path: Optional[str | Path] = None,
    show: bool = True,
):
    """Plot scalar diagnostic histories recorded by ``model.run``."""
    if not getattr(model, "history", None) or not model.history.get("time"):
        raise ValueError("No diagnostic history is available. Run the model first.")

    t = np.asarray(model.history["time"])
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)

    axes[0, 0].plot(t, model.history["kinetic_energy"], label="KE")
    axes[0, 0].plot(t, model.history["potential_energy_anomaly"], label="PE anomaly")
    axes[0, 0].set_title("Energy diagnostics")
    axes[0, 0].legend()

    axes[0, 1].plot(t, model.history["rms_zeta"], label="RMS zeta")
    axes[0, 1].plot(t, model.history["rms_jacobian"], label="RMS J(h,theta)")
    axes[0, 1].set_title("Circulation and gradient interaction")
    axes[0, 1].legend()

    axes[1, 0].plot(t, model.history["weighted_abs_sin_alpha"])
    axes[1, 0].set_ylim(0.0, 1.05)
    axes[1, 0].set_title("Gradient misalignment")
    axes[1, 0].set_ylabel(r"weighted $|\sin\alpha|$")

    axes[1, 1].plot(t, model.history["mass_relative_drift"], label="mass")
    axes[1, 1].plot(
        t, model.history["thermal_content_relative_drift"], label="h theta"
    )
    axes[1, 1].plot(t, model.history["energy_relative_drift"], label="energy")
    axes[1, 1].set_title("Conservation drift")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.set_xlabel("time")
        ax.grid(alpha=0.25)

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    return fig, axes


def demo(save_path: str | Path = "gradient_interaction.png"):
    """Generate a small orthogonal-gradient example using the updated model."""
    from thermal_swe_model import ThermalShallowWater2D, periodic_mode

    model = ThermalShallowWater2D(nx=128, ny=128, H0=10.0, cfl=0.30)
    eta0 = periodic_mode(model.X, model.Y, 0.30, 1, 0, model.lx, model.ly)
    theta0 = 1.0e-3 + periodic_mode(
        model.X, model.Y, 8.0e-5, 0, 1, model.lx, model.ly
    )
    model.set_initial_fields(eta_init=eta0, theta_init=theta0)
    model.run(t_end=0.5, diag_interval=5, log_interval=1000)
    plot_gradient_interaction(model, save_path=save_path, show=False)
    return model


if __name__ == "__main__":
    demo()
