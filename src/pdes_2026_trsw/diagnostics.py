"""Pure diagnostics for the periodic Arakawa C-grid TRSW model.

Two-dimensional inputs use internal (x,y) ordering.  No function mutates the
solver state.  Dynamical buoyancy is theta=gamma**2.
"""
import numpy as np
from . import parameters as p

from .trsw_rk4 import (
    xp,
    xm,
    yp,
    ym,
    u_to_center,
    v_to_center,
)


def _spacing(dx, dy):
    return (
        float(p.dx if dx is None else dx),
        float(p.dy if dy is None else dy),
    )


def scalar_gradient(a, dx=None, dy=None):
    """Second-order centred periodic gradient of a scalar-centred field."""
    dx, dy = _spacing(dx, dy)

    a = np.asarray(
        a,
        dtype=np.float64,
    )

    return (
        (xp(a) - xm(a)) / (2.0 * dx),
        (yp(a) - ym(a)) / (2.0 * dy),
    )


def thermodynamic_fields(
    gamma,
    Fr=None,
    rho_ref=None,
):
    gamma = np.asarray(
        gamma,
        dtype=np.float64,
    )

    Fr = float(
        p.Fr if Fr is None else Fr
    )

    rho_ref = float(
        p.rho_ref
        if rho_ref is None
        else rho_ref
    )

    theta = gamma**2
    theta_rho = Fr**2 * theta
    rho = rho_ref * (1.0 - theta_rho)

    return theta, theta_rho, rho
def thickness(
    xi,
    D_ref=None,
    require_positive=True,
):
    D = (
        float(
            p.D_ref
            if D_ref is None
            else D_ref
        )
        + np.asarray(
            xi,
            dtype=np.float64,
        )
    )

    if not np.all(np.isfinite(D)):
        raise ValueError(
            "D contains non-finite values"
        )

    if (
        require_positive
        and np.any(D <= 0.0)
    ):
        raise ValueError(
            "D must be positive everywhere"
        )

    return D

def signed_jacobian(
    D,
    theta,
    dx=None,
    dy=None,
):
    Dx, Dy = scalar_gradient(
        D,
        dx,
        dy,
    )

    tx, ty = scalar_gradient(
        theta,
        dx,
        dy,
    )

    return Dx * ty - Dy * tx


def misalignment_angle(
    D,
    theta,
    dx=None,
    dy=None,
    relative_tolerance=None,
    absolute_tolerance=None,
):
    """Angle in [0,pi], NaN where either gradient direction is undefined."""
    Dx, Dy = scalar_gradient(
        D,
        dx,
        dy,
    )

    tx, ty = scalar_gradient(
        theta,
        dx,
        dy,
    )

    magD = np.hypot(
        Dx,
        Dy,
    )

    magt = np.hypot(
        tx,
        ty,
    )

    rel = float(
        p.diagnostic_gradient_relative_tolerance
        if relative_tolerance is None
        else relative_tolerance
    )

    absolute = float(
        p.diagnostic_gradient_absolute_tolerance
        if absolute_tolerance is None
        else absolute_tolerance
    )

    scaleD = (
        float(np.nanmax(magD))
        if magD.size
        else 0.0
    )

    scalet = (
        float(np.nanmax(magt))
        if magt.size
        else 0.0
    )

    tolD = max(
        absolute,
        rel * scaleD,
    )

    tolt = max(
        absolute,
        rel * scalet,
    )

    valid = (
        np.isfinite(magD)
        & np.isfinite(magt)
        & (magD > tolD)
        & (magt > tolt)
    )

    angle = np.full(
        np.shape(D),
        np.nan,
        dtype=np.float64,
    )

    dot = (
        Dx * tx
        + Dy * ty
    )

    cosine = np.empty_like(
        angle
    )

    cosine[valid] = np.clip(
        dot[valid]
        / (
            magD[valid]
            * magt[valid]
        ),
        -1.0,
        1.0,
    )

    angle[valid] = np.arccos(
        cosine[valid]
    )

    return angle
def relative_vorticity_corner(
    u,
    v,
    dx=None,
    dy=None,
):
    """C-grid curl at corners (i+1/2,j+1/2)."""
    dx, dy = _spacing(
        dx,
        dy,
    )

    return (
        (xp(v) - v) / dx
        - (yp(u) - u) / dy
    )


def corner_to_scalar(corner):
    """Average the four surrounding corners to scalar centre (i,j)."""
    return 0.25 * (
        corner
        + xm(corner)
        + ym(corner)
        + xm(ym(corner))
    )


def relative_vorticity(
    u,
    v,
    dx=None,
    dy=None,
):
    return corner_to_scalar(
        relative_vorticity_corner(
            u,
            v,
            dx,
            dy,
        )
    )


def total_vorticity(
    zeta,
    f0=None,
    epsilon=None,
):
    f0 = float(
        p.f0
        if f0 is None
        else f0
    )

    epsilon = float(
        p.epsilon
        if epsilon is None
        else epsilon
    )

    return (
        f0
        + epsilon
        * np.asarray(
            zeta,
            dtype=np.float64,
        )
    )

def potential_vorticity(
    total,
    D,
):
    D = np.asarray(
        D,
        dtype=np.float64,
    )

    if (
        np.any(D <= 0.0)
        or not np.all(np.isfinite(D))
    ):
        raise ValueError(
            "potential vorticity requires positive finite D"
        )

    return (
        np.asarray(
            total,
            dtype=np.float64,
        )
        / D
    )


def pv_source(
    jacobian,
    D,
):
    D = np.asarray(
        D,
        dtype=np.float64,
    )

    if (
        np.any(D <= 0.0)
        or not np.all(np.isfinite(D))
    ):
        raise ValueError(
            "PV source requires positive finite D"
        )

    return (
        np.asarray(
            jacobian,
            dtype=np.float64,
        )
        / (2.0 * D)
    )

def temporal_derivative(
    q,
    dt,
):
    """Second-order q_t for a uniformly spaced time history (time,x,y)."""
    q = np.asarray(
        q,
        dtype=np.float64,
    )

    if (
        q.ndim < 1
        or q.shape[0] < 3
    ):
        raise ValueError(
            "at least three time records are required"
        )

    dt = float(dt)

    if dt <= 0.0:
        raise ValueError(
            "dt must be positive"
        )

    out = np.empty_like(q)

    out[1:-1] = (
        q[2:]
        - q[:-2]
    ) / (2.0 * dt)

    out[0] = (
        -3.0 * q[0]
        + 4.0 * q[1]
        - q[2]
    ) / (2.0 * dt)

    out[-1] = (
        3.0 * q[-1]
        - 4.0 * q[-2]
        + q[-3]
    ) / (2.0 * dt)

    return out

def material_pv_tendency(
    q_t,
    q,
    u,
    v,
    dx=None,
    dy=None,
):
    """q_t + u_c q_x + v_c q_y at scalar centres."""
    qx, qy = scalar_gradient(
        q,
        dx,
        dy,
    )

    return (
        np.asarray(q_t)
        + u_to_center(u) * qx
        + v_to_center(v) * qy
    )


def rms(a):
    a = np.asarray(
        a,
        dtype=np.float64,
    )

    return float(
        np.sqrt(
            np.nanmean(
                a * a
            )
        )
    )

def scalar_metrics(
    jacobian,
    zeta,
    source,
    tendency=None,
    residual=None,
    dx=None,
    dy=None,
):
    dx, dy = _spacing(
        dx,
        dy,
    )

    result = {
        "signed_jacobian_rms":
            rms(jacobian),

        "vorticity_rms":
            rms(zeta),

        "vorticity_max_abs":
            float(
                np.nanmax(
                    np.abs(zeta)
                )
            ),

        "enstrophy":
            float(
                0.5
                * np.nansum(
                    np.asarray(zeta)**2
                )
                * dx
                * dy
            ),

        "pv_source_rms":
            rms(source),
    }

    if tendency is not None:
        result[
            "material_pv_tendency_rms"
        ] = rms(tendency)

    if residual is not None:
        result[
            "pv_budget_residual_rms"
        ] = rms(residual)

    return result

def instantaneous_diagnostics(
    u,
    v,
    xi,
    gamma,
    dx=None,
    dy=None,
    D_ref=None,
    Fr=None,
    rho_ref=None,
    f0=None,
    epsilon=None,
):
    """All state-local diagnostics for one completed prognostic state."""
    D = thickness(
        xi,
        D_ref,
        require_positive=True,
    )

    theta, theta_rho, rho = (
        thermodynamic_fields(
            gamma,
            Fr,
            rho_ref,
        )
    )

    J = signed_jacobian(
        D,
        theta,
        dx,
        dy,
    )

    zeta = relative_vorticity(
        u,
        v,
        dx,
        dy,
    )

    total = total_vorticity(
        zeta,
        f0,
        epsilon,
    )

    q = potential_vorticity(
        total,
        D,
    )

    source = pv_source(
        J,
        D,
    )

    angle = misalignment_angle(
        D,
        theta,
        dx,
        dy,
    )

    return {
        "D": D,
        "theta": theta,
        "theta_rho": theta_rho,
        "rho": rho,
        "misalignment_angle": angle,
        "signed_jacobian": J,
        "relative_vorticity": zeta,
        "total_vorticity": total,
        "potential_vorticity": q,
        "pv_source": source,
    }

