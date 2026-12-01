"""Analytic, manufactured and NetCDF regression tests for the revised diagnostics."""
import numpy as np
import pytest
import os

from . import diagnostics as dg
from .import parameters as p

from  .saver import (
    data_saver,
    SPATIAL_DIAGNOSTICS,
    SCALAR_DIAGNOSTICS,
)


def periodic_grid(n):
    L = 2 * np.pi
    h = L / n

    x = h * np.arange(n)
    y = h * np.arange(n)

    return (
        x,
        y,
        h,
        np.meshgrid(
            x,
            y,
            indexing="ij",
        ),
    )


def l2(a):
    return float(
        np.sqrt(
            np.mean(
                np.asarray(a)**2
            )
        )
    )
def test_centered_gradient_convergence():
    errors = []

    for n in (
        32,
        64,
        128,
    ):
        x, y, h, (X, Y) = (
            periodic_grid(n)
        )

        phi = (
            np.sin(2 * X)
            * np.cos(3 * Y)
        )

        ex = (
            2
            * np.cos(2 * X)
            * np.cos(3 * Y)
        )

        ey = (
            -3
            * np.sin(2 * X)
            * np.sin(3 * Y)
        )

        px, py = (
            dg.scalar_gradient(
                phi,
                h,
                h,
            )
        )

        errors.append(
            np.hypot(
                l2(px - ex),
                l2(py - ey),
            )
        )

    assert (
        errors[0]
        / errors[1]
        > 3.5
    )

    assert (
        errors[1]
        / errors[2]
        > 3.5
    )
def test_signed_jacobian_sign_antisymmetry_and_convergence():
    errors = []

    A = 0.2
    B = 0.3

    for n in (
        32,
        64,
        128,
    ):
        x, y, h, (X, Y) = (
            periodic_grid(n)
        )

        D = (
            1
            + A
            * np.sin(2 * X)
        )

        th = (
            0.5
            + B
            * np.sin(3 * Y)
        )

        exact = (
            A
            * B
            * 2
            * 3
            * np.cos(2 * X)
            * np.cos(3 * Y)
        )

        J = dg.signed_jacobian(
            D,
            th,
            h,
            h,
        )

        errors.append(
            l2(
                J
                - exact
            )
        )


        assert np.allclose(
            dg.signed_jacobian(
                th,
                D,
                h,
                h,
            ),
            -J,
            atol=2e-14,
        )

        assert (
            abs(
                J.mean()
            )
            < 2e-14
        )

        assert (
            J[0, 0]
            > 0
        )

    assert (
        errors[0]
        / errors[1]
        > 3.5
    )

    assert (
        errors[1]
        / errors[2]
        > 3.5
    )


def test_misalignment_angle_cases_mask_and_range():
    x, y, h, (X, Y) = (
        periodic_grid(64)
    )

    D = (
        2
        + np.sin(X)
    )

    aligned = (
        dg.misalignment_angle(
            D,
            4
            + 2
            * np.sin(X),
            h,
            h,
        )
    )

    anti = (
        dg.misalignment_angle(
            D,
            4
            - 2
            * np.sin(X),
            h,
            h,
        )
    )

    orth = (
        dg.misalignment_angle(
            D,
            4
            + np.sin(Y),
            h,
            h,
        )
    )

    valid = np.isfinite(
        aligned
    )

    assert (
        np.nanmax(
            np.abs(
                aligned[valid]
            )
        )
        < 3e-8
    )

    assert (
        np.nanmax(
            np.abs(
                anti[
                    np.isfinite(
                        anti
                    )
                ]
                - np.pi
            )
        )
        < 3e-8
    )

    assert (
        np.nanmax(
            np.abs(
                orth[
                    np.isfinite(
                        orth
                    )
                ]
                - np.pi / 2
            )
        )
        < 3e-8
    )


    undefined = (
        dg.misalignment_angle(
            D,
            np.ones_like(D),
            h,
            h,
        )
    )

    assert np.isnan(
        undefined
    ).all()

    general = (
        dg.misalignment_angle(
            2
            + np.sin(X)
            + 0.2
            * np.cos(Y),

            3
            + 0.3
            * np.cos(
                X - Y
            ),

            h,
            h,
        )
    )

    f = general[
        np.isfinite(
            general
        )
    ]

    assert f.size

    assert np.all(
        (f >= 0)
        & (f <= np.pi)
    )

def test_periodic_streamfunction_vorticity_and_convergence():
    errors = []

    kx = 2
    ky = 3

    for n in (
        32,
        64,
        128,
    ):
        x, y, h, (X, Y) = (
            periodic_grid(n)
        )

        xu = (
            x
            + h / 2
        )

        yv = (
            y
            + h / 2
        )

        Xu, Yu = np.meshgrid(
            xu,
            y,
            indexing="ij",
        )

        Xv, Yv = np.meshgrid(
            x,
            yv,
            indexing="ij",
        )

        u = (
            -ky
            * np.sin(
                kx * Xu
            )
            * np.cos(
                ky * Yu
            )
        )

        v = (
            kx
            * np.cos(
                kx * Xv
            )
            * np.sin(
                ky * Yv
            )
        )

        exact = (
            -(
                kx * kx
                + ky * ky
            )
            * np.sin(
                kx * X
            )
            * np.sin(
                ky * Y
            )
        )


        z = (
            dg.relative_vorticity(
                u,
                v,
                h,
                h,
            )
        )

        errors.append(
            l2(
                z
                - exact
            )
        )

    assert (
        errors[0]
        / errors[1]
        > 3.4
    )

    assert (
        errors[1]
        / errors[2]
        > 3.4
    )

def test_epsilon_weighted_total_vorticity_and_pv_regression():
    z = np.array(
        [
            [
                1.0,
                -2.0,
            ],
            [
                3.0,
                4.0,
            ],
        ]
    )

    total = (
        dg.total_vorticity(
            z,
            f0=1.2,
            epsilon=0.07,
        )
    )

    assert np.array_equal(
        total,
        1.2
        + 0.07
        * z,
    )

    assert not np.allclose(
        total,
        1.2
        + z,
    )

    D = np.array(
        [
            [
                1.0,
                2.0,
            ],
            [
                0.5,
                1.5,
            ],
        ]
    )


    assert np.allclose(
        dg.potential_vorticity(
            total,
            D,
        ),
        total / D,
    )

    with pytest.raises(
        ValueError
    ):
        dg.potential_vorticity(
            total,
            np.array(
                [
                    [
                        1.0,
                        0.0,
                    ],
                    [
                        1.0,
                        1.0,
                    ],
                ]
            ),
        )


def test_pv_source_zero_sign_and_formula():
    x, y, h, (X, Y) = (
        periodic_grid(64)
    )

    D = (
        2
        + 0.2
        * np.sin(X)
    )

    aligned = (
        3
        + 0.4
        * np.sin(X)
    )

    assert (
        np.max(
            np.abs(
                dg.pv_source(
                    dg.signed_jacobian(
                        D,
                        aligned,
                        h,
                        h,
                    ),
                    D,
                )
            )
        )
        < 2e-14
    )

    theta = (
        3
        + 0.3
        * np.sin(
            2 * Y
        )
    )

    J = dg.signed_jacobian(
        D,
        theta,
        h,
        h,
    )

    source = dg.pv_source(
        J,
        D,
    )

    exact = (
        (
            0.2
            * np.cos(X)
        )
        * (
            0.6
            * np.cos(
                2 * Y
            )
        )
        / (
            2
            * D
        )
    )

    assert (
        l2(
            source
            - exact
        )
        < 2e-3
    )

    swapped = (
        dg.pv_source(
            dg.signed_jacobian(
                theta,
                D,
                h,
                h,
            ),
            D,
        )
    )

    assert np.allclose(
        swapped,
        -source,
    )

def travelling_error(n):
    x, y, h, (X, Y) = (
        periodic_grid(n)
    )

    U = 0.7
    dt = 0.2 * h / U

    times = (
        dt
        * np.arange(5)
    )

    q = np.array(
        [
            2
            + 0.2
            * np.sin(
                2
                * (
                    X
                    - U * t
                )
            )
            for t
            in times
        ]
    )

    qt = (
        dg.temporal_derivative(
            q,
            dt,
        )
    )

    u = np.full_like(
        X,
        U,
    )

    v = np.zeros_like(
        X
    )

    errs = [
        l2(
            dg.material_pv_tendency(
                qt[k],
                q[k],
                u,
                v,
                h,
                h,
            )
        )
        for k
        in range(5)
    ]

    return max(
        errs
    )
def test_material_derivative_travelling_wave_and_endpoint_convergence():
    e = [
        travelling_error(n)
        for n
        in (
            32,
            64,
            128,
        )
    ]

    assert (
        e[0]
        / e[1]
        > 3.2
    )

    assert (
        e[1]
        / e[2]
        > 3.2
    )

def test_manufactured_material_source():
    x, y, h, (X, Y) = (
        periodic_grid(40)
    )

    dt = 0.01

    S = (
        np.sin(X)
        * np.cos(
            2 * Y
        )
    )

    times = (
        dt
        * np.arange(4)
    )

    q = np.array(
        [
            1
            + t * S
            for t
            in times
        ]
    )

    qt = (
        dg.temporal_derivative(
            q,
            dt,
        )
    )

    zero = np.zeros_like(
        X
    )

    for k in range(4):
        tendency = (
            dg.material_pv_tendency(
                qt[k],
                q[k],
                zero,
                zero,
                h,
                h,
            )
        )

        assert np.allclose(
            tendency,
            S,
            atol=2e-13,
        )

def test_netcdf_schema_formula_roundtrip_and_endpoint_formulas(
    tmp_path,
    monkeypatch,
):
    from netCDF4 import Dataset

    nx = 6
    ny = 5
    nt = 3

    Lx = 2 * np.pi
    Ly = 2 * np.pi

    dx = Lx / nx
    dy = Ly / ny

    dt = 0.1

    x = (
        dx
        * np.arange(nx)
    )

    y = (
        dy
        * np.arange(ny)
    )

    X, Y = np.meshgrid(
        x,
        y,
        indexing="ij",
    )

    monkeypatch.setattr(
        p,
        "nx",
        nx,
    )

    monkeypatch.setattr(
        p,
        "ny",
        ny,
    )

    monkeypatch.setattr(
        p,
        "nt",
        nt,
    )

    monkeypatch.setattr(
        p,
        "dx",
        dx,
    )

    monkeypatch.setattr(
        p,
        "dy",
        dy,
    )


    monkeypatch.setattr(
        p,
        "x",
        x,
    )

    monkeypatch.setattr(
        p,
        "y",
        y,
    )

    monkeypatch.setattr(
        p,
        "xu",
        x + dx / 2,
    )

    monkeypatch.setattr(
        p,
        "yv",
        y + dy / 2,
    )

    monkeypatch.setattr(
        p,
        "t",
        dt
        * np.arange(nt),
    )

    monkeypatch.setattr(
        p,
        "dt",
        dt,
    )

    u = np.zeros(
        (
            nx,
            ny,
            nt,
        )
    )

    v = np.zeros_like(
        u
    )

    xi = np.empty_like(
        u
    )

    gamma = np.empty_like(
        u
    )

    for k in range(nt):
        xi[:, :, k] = (
            0.05
            * (1 + k)
            * np.sin(X)
            * np.cos(Y)
        )

        gamma[:, :, k] = (
            1.1
            + 0.01 * k
        )

    monkeypatch.setattr(
        p,
        "u",
        u,
    )

    monkeypatch.setattr(
        p,
        "v",
        v,
    )

    monkeypatch.setattr(
        p,
        "xi",
        xi,
    )

    monkeypatch.setattr(
        p,
        "gamma",
        gamma,
    )

    out = (
        tmp_path
        / "roundtrip.nc"
    )

    data_saver(
        out
    )

    with Dataset(
        out
    ) as nc:

        for name in (
            SPATIAL_DIAGNOSTICS
        ):
            assert (
                nc.variables[
                    name
                ].dimensions
                == (
                    "time",
                    "y",
                    "x",
                )
            )

        for name in (
            SCALAR_DIAGNOSTICS
        ):
            assert (
                nc.variables[
                    name
                ].dimensions
                == (
                    "time",
                )
            )

        gamma_nc = np.asarray(
            nc["gamma"][:]
        )

        theta = np.asarray(
            nc["theta"][:]
        )

        D = np.asarray(
            nc["D"][:]
        )

        z = np.asarray(
            nc[
                "relative_vorticity"
            ][:]
        )

        total = np.asarray(
            nc[
                "total_vorticity"
            ][:]
        )

        q = np.asarray(
            nc[
                "potential_vorticity"
            ][:]
        )

        J = np.asarray(
            nc[
                "signed_jacobian"
            ][:]
        )

        source = np.asarray(
            nc[
                "pv_source"
            ][:]
        )

        assert np.allclose(
            theta,
            gamma_nc**2,
        )


        assert np.allclose(
            np.asarray(
                nc[
                    "theta_rho"
                ][:]
            ),
            float(p.Fr)**2
            * theta,)
       ## `parameters.py`


#```python```
"""Shared configuration and prognostic storage for the periodic C-grid TRSW model.

Internal history ordering is (x, y, time). Only u, v, xi and gamma are
prognostic. Diagnostic histories are deliberately not allocated here.
"""
import numpy as np

# Grid: unique periodic points; no duplicated endpoint.
nx = 64
ny = 64
xmin, xmax = -np.pi, np.pi
ymin, ymax = -np.pi, np.pi
Lx, Ly = xmax - xmin, ymax - ymin
dx, dy = Lx / nx, Ly / ny

x = xmin + dx * np.arange(nx, dtype=np.float64)
y = ymin + dy * np.arange(ny, dtype=np.float64)

xu = xmin + dx * (np.arange(nx, dtype=np.float64) + 0.5)
yv = ymin + dy * (np.arange(ny, dtype=np.float64) + 0.5)

xx, yy = np.meshgrid(x, y, indexing="ij")

# Nondimensional TRSW parameters.
epsilon = np.float64(0.1)
Fr = np.float64(0.1)
f0 = np.float64(1.0)
D_ref = np.float64(1.0)
rho_ref = np.float64(1025.0)

# Time integration.
dt = np.float64(0.005)
tend = np.float64(10.0)
nt = int(round(tend / dt)) + 1
t = dt * np.arange(nt, dtype=np.float64)

# Initial free-surface displacement.
xi_amplitude = np.float64(-0.01)
xi_sigma = np.float64(0.75)

# Thermal initial condition.
# theta_rho = (rho_ref-rho)/rho_ref
# theta = gamma**2 = theta_rho/Fr**2
thermal_input_mode = "theta_rho"  # "rho", "theta_rho", or "gamma"

theta_rho_ref = np.float64(0.01)
theta_rho_amplitude = np.float64(0.001)

# Diagnostic angle tolerances.
diagnostic_gradient_relative_tolerance = np.float64(1.0e-10)
diagnostic_gradient_absolute_tolerance = np.float64(1.0e-14)
# Output.
fname = "trsw_cgrid_periodic.nc"

# Prognostic histories.
#
# xi[i,j], gamma[i,j] : scalar centres
# u[i,j]              : u_(i+1/2,j)
# v[i,j]              : v_(i,j+1/2)
u = np.empty((nx, ny, nt), dtype=np.float64)
v = np.empty((nx, ny, nt), dtype=np.float64)
xi = np.empty((nx, ny, nt), dtype=np.float64)
gamma = np.empty((nx, ny, nt), dtype=np.float64)