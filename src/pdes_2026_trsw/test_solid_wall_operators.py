"""Independent acceptance benchmark for solid_wall_operators.py.

The analytic expected values are constructed independently of the
implementation.

The benchmark checks:

    - second-order bounded scalar gradients,
    - fixed-trace thermal gradients,
    - absence of opposite-wall leakage,
    - exact impermeability,
    - staggered-grid interpolation,
    - conservative wall fluxes,
    - bounded C-grid relative vorticity,
    - signed Jacobian and PV source,
    - epsilon-weighted potential vorticity,
    - material PV advection,
    - misalignment-angle behaviour.

Phase-B full-model grid/time convergence is intentionally excluded.
"""

import importlib
import os

import numpy as np
import pytest


# ---------------------------------------------------------------------
# Operator-module adapter.
#
# By default the benchmark imports:
#
#     solid_wall_operators
#
# A different implementation can be tested by setting:
#
#     SOLID_WALL_OPERATORS_MODULE=<module_name>
# ---------------------------------------------------------------------

MODULE_NAME = os.environ.get(
    "SOLID_WALL_OPERATORS_MODULE",
    "solid_wall_operators",
)

op = importlib.import_module(
    MODULE_NAME
)


def grid(n):
    """Construct a bounded rectangular scalar/C-grid geometry."""

    Lx = 2.0
    Ly = 1.5

    dx = Lx / n
    dy = Ly / n

    # Scalar centres.
    x = (
        np.arange(
            n,
            dtype=np.float64,
        )
        + 0.5
    ) * dx

    y = (
        np.arange(
            n,
            dtype=np.float64,
        )
        + 0.5
    ) * dy

    # Wall-normal face coordinates.
    xu = (
        np.arange(
            n + 1,
            dtype=np.float64,
        )
        * dx
    )

    yv = (
        np.arange(
            n + 1,
            dtype=np.float64,
        )
        * dy
    )

    return (
        Lx,
        Ly,
        dx,
        dy,
        x,
        y,
        xu,
        yv,
    )


def l2(a):
    """Discrete RMS/L2-style error measure."""

    a = np.asarray(
        a,
        dtype=np.float64,
    )

    return float(
        np.sqrt(
            np.mean(
                a**2
            )
        )
    )


def test_scalar_gradient_second_order_and_no_leakage():
    """Generic bounded scalar gradients should be second order.

    The west-wall derivative must not depend on east-wall data.
    """

    errors = []

    for n in (
        24,
        48,
        96,
    ):

        (
            Lx,
            Ly,
            dx,
            dy,
            x,
            y,
            _,
            _,
        ) = grid(n)

        X, Y = np.meshgrid(
            x,
            y,
            indexing="ij",
        )

        field = (
            np.exp(
                0.3 * X
            )
            + 0.2 * Y**3
        )

        exact_x = (
            0.3
            * np.exp(
                0.3 * X
            )
        )

        exact_y = (
            0.6
            * Y**2
        )

        numerical_x, numerical_y = (
            op.scalar_gradient(
                field,
                dx,
                dy,
            )
        )

        error = np.hypot(
            l2(
                numerical_x
                - exact_x
            ),
            l2(
                numerical_y
                - exact_y
            ),
        )

        errors.append(
            error
        )

    # -------------------------------------------------------------
    # Second-order convergence should reduce the error by
    # approximately four when the grid spacing is halved.
    # -------------------------------------------------------------

    assert (
        errors[0]
        / errors[1]
        > 3.2
    )

    assert (
        errors[1]
        / errors[2]
        > 3.2
    )

    # -------------------------------------------------------------
    # Explicit no-opposite-wall-leakage test.
    #
    # Modify only the east-most scalar column by an enormous amount.
    # The west-wall derivative must remain bitwise unchanged.
    # -------------------------------------------------------------

    modified = field.copy()

    modified[-1, :] += (
        1.0e9
    )

    original_west = (
        op.scalar_gradient(
            field,
            dx,
            dy,
        )[0][0, :]
    )

    modified_west = (
        op.scalar_gradient(
            modified,
            dx,
            dy,
        )[0][0, :]
    )

    assert np.array_equal(
        original_west,
        modified_west,
    )


def test_trace_gradient_allows_nonzero_normal_derivative_and_is_second_order():
    """Fixed-trace thermal gradients should be second order.

    The test field has a constant value on every geometric wall but
    nonzero normal derivatives there.
    """

    errors = []

    C = 1.2
    amplitude = 0.1

    for n in (
        24,
        48,
        96,
    ):

        (
            Lx,
            Ly,
            dx,
            dy,
            x,
            y,
            _,
            _,
        ) = grid(n)

        X, Y = np.meshgrid(
            x,
            y,
            indexing="ij",
        )

        theta = (
            C
            + amplitude
            * np.sin(
                np.pi
                * X
                / Lx
            )
            * np.sin(
                np.pi
                * Y
                / Ly
            )
        )

        exact_x = (
            amplitude
            * np.pi
            / Lx
            * np.cos(
                np.pi
                * X
                / Lx
            )
            * np.sin(
                np.pi
                * Y
                / Ly
            )
        )

        exact_y = (
            amplitude
            * np.pi
            / Ly
            * np.sin(
                np.pi
                * X
                / Lx
            )
            * np.cos(
                np.pi
                * Y
                / Ly
            )
        )

        numerical_x, numerical_y = (
            op.scalar_gradient_with_trace(
                theta,
                dx,
                dy,
                C,
            )
        )

        error = np.hypot(
            l2(
                numerical_x
                - exact_x
            ),
            l2(
                numerical_y
                - exact_y
            ),
        )

        errors.append(
            error
        )

    assert (
        errors[0]
        / errors[1]
        > 3.1
    )

    assert (
        errors[1]
        / errors[2]
        > 3.1
    )

    # -------------------------------------------------------------
    # The fixed constant boundary trace must not be interpreted as
    # a zero-normal-gradient condition.
    # -------------------------------------------------------------

    assert (
        np.max(
            np.abs(
                numerical_x[
                    0,
                    1:-1,
                ]
            )
        )
        > 1.0e-3
    )

    assert (
        np.max(
            np.abs(
                numerical_y[
                    1:-1,
                    0,
                ]
            )
        )
        > 1.0e-3
    )


def test_impermeability_exact_and_idempotent():
    """Wall-normal velocity enforcement must be exact and idempotent."""

    rng = np.random.default_rng(
        2
    )

    u = rng.normal(
        size=(
            17,
            12,
        )
    )

    v = rng.normal(
        size=(
            16,
            13,
        )
    )

    u1, v1 = (
        op.enforce_impermeability(
            u,
            v,
        )
    )

    u2, v2 = (
        op.enforce_impermeability(
            u1,
            v1,
        )
    )

    # West/east normal velocity.
    assert np.array_equal(
        u1[
            [0, -1],
            :,
        ],
        np.zeros_like(
            u1[
                [0, -1],
                :,
            ]
        ),
    )

    # South/north normal velocity.
    assert np.array_equal(
        v1[
            :,
            [0, -1],
        ],
        np.zeros_like(
            v1[
                :,
                [0, -1],
            ]
        ),
    )

    # Applying the projection twice must change nothing.
    assert np.array_equal(
        u1,
        u2,
    )

    assert np.array_equal(
        v1,
        v2,
    )


def test_interpolations_affine_exact_on_active_faces():
    """Affine interpolation is exact where interpolated face values are active.

    The no-trace outer scalar-to-u/v entries are documented placeholders on
    constrained wall-normal faces, not physical interpolation targets.
    """

    n = 24

    (
        Lx,
        Ly,
        dx,
        dy,
        x,
        y,
        xu,
        yv,
    ) = grid(n)

    X, Y = np.meshgrid(
        x,
        y,
        indexing="ij",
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

    # -------------------------------------------------------------
    # Scalar affine field.
    # -------------------------------------------------------------

    scalar = (
        2.0
        + 3.0 * X
        - 4.0 * Y
    )

    scalar_u = op.scalar_to_u(
        scalar
    )

    scalar_v = op.scalar_to_v(
        scalar
    )

    exact_u = (
        2.0
        + 3.0 * Xu
        - 4.0 * Yu
    )

    exact_v = (
        2.0
        + 3.0 * Xv
        - 4.0 * Yv
    )

    # Interior u/v faces are dynamically active and must be affine exact.
    assert np.allclose(
        scalar_u[1:-1, :],
        exact_u[1:-1, :],
        atol=2.0e-14,
    )

    assert np.allclose(
        scalar_v[:, 1:-1],
        exact_v[:, 1:-1],
        atol=2.0e-14,
    )

    # Without a geometric trace, scalar_to_u/v deliberately copy the nearest
    # scalar centre into constrained outer wall-normal placeholder entries.
    # Test that documented contract explicitly instead of interpreting those
    # placeholders as physical boundary interpolation values.
    assert np.array_equal(scalar_u[0, :], scalar[0, :])
    assert np.array_equal(scalar_u[-1, :], scalar[-1, :])
    assert np.array_equal(scalar_v[:, 0], scalar[:, 0])
    assert np.array_equal(scalar_v[:, -1], scalar[:, -1])

    # -------------------------------------------------------------
    # Affine staggered velocity fields.
    # -------------------------------------------------------------

    u = (
        1.0
        + 2.0 * Xu
        + 3.0 * Yu
    )

    v = (
        -2.0
        + 4.0 * Xv
        - 5.0 * Yv
    )

    # -------------------------------------------------------------
    # Face-to-centre interpolation.
    # -------------------------------------------------------------

    u_center = op.u_to_center(
        u
    )

    v_center = op.v_to_center(
        v
    )

    assert np.allclose(
        u_center,
        (
            1.0
            + 2.0 * X
            + 3.0 * Y
        ),
    )

    assert np.allclose(
        v_center,
        (
            -2.0
            + 4.0 * X
            - 5.0 * Y
        ),
    )

    # -------------------------------------------------------------
    # Cross-velocity interpolation.
    # -------------------------------------------------------------

    v_at_u = op.v_to_u(
        v
    )

    u_at_v = op.u_to_v(
        u
    )

    exact_v_at_u = (
        -2.0 + 4.0 * Xu - 5.0 * Yu
    )
    exact_u_at_v = (
        1.0 + 2.0 * Xv + 3.0 * Yv
    )

    # Cross velocities are affine exact only on the active target faces.
    assert np.allclose(
        v_at_u[1:-1, :],
        exact_v_at_u[1:-1, :],
        atol=5.0e-14,
    )
    assert np.allclose(
        u_at_v[:, 1:-1],
        exact_u_at_v[:, 1:-1],
        atol=5.0e-14,
    )

    # Target wall-normal faces are constrained degrees of freedom, and their
    # cross-velocity entries are documented exact-zero placeholders.
    assert np.array_equal(v_at_u[[0, -1], :], np.zeros_like(v_at_u[[0, -1], :]))
    assert np.array_equal(u_at_v[:, [0, -1]], np.zeros_like(u_at_v[:, [0, -1]]))


def test_flux_divergence_telescopes_to_zero():
    """Closed-wall conservative flux divergence must telescope exactly."""

    n = 31

    (
        _,
        _,
        dx,
        dy,
        _,
        _,
        _,
        _,
    ) = grid(n)

    rng = np.random.default_rng(
        4
    )

    flux_x = rng.normal(
        size=(
            n + 1,
            n,
        )
    )

    flux_y = rng.normal(
        size=(
            n,
            n + 1,
        )
    )

    # -------------------------------------------------------------
    # Zero normal flux on all physical walls.
    # -------------------------------------------------------------

    flux_x[
        [0, -1],
        :,
    ] = 0.0

    flux_y[
        :,
        [0, -1],
    ] = 0.0

    divergence = (
        op.flux_divergence(
            flux_x,
            flux_y,
            dx,
            dy,
        )
    )

    domain_integral = (
        np.sum(
            divergence
        )
        * dx
        * dy
    )

    assert abs(
        domain_integral
    ) < 5.0e-13


def _velocity(n):
    """Manufactured bounded velocity field with analytic vorticity.

    Define the streamfunction

        psi =
            sin^2(pi x / Lx)
            sin^2(pi y / Ly).

    Then

        u = -psi_y

    and

        v = psi_x.

    The normal velocity vanishes on every physical wall.
    """

    (
        Lx,
        Ly,
        dx,
        dy,
        x,
        y,
        xu,
        yv,
    ) = grid(n)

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

    X, Y = np.meshgrid(
        x,
        y,
        indexing="ij",
    )

    u = (
        -(
            np.pi
            / Ly
        )
        * np.sin(
            np.pi
            * Xu
            / Lx
        ) ** 2
        * np.sin(
            2.0
            * np.pi
            * Yu
            / Ly
        )
    )

    v = (
        (
            np.pi
            / Lx
        )
        * np.sin(
            2.0
            * np.pi
            * Xv
            / Lx
        )
        * np.sin(
            np.pi
            * Yv
            / Ly
        ) ** 2
    )

    # -------------------------------------------------------------
    # zeta = v_x - u_y.
    # -------------------------------------------------------------

    exact = (
        2.0
        * (
            np.pi
            / Lx
        ) ** 2
        * np.cos(
            2.0
            * np.pi
            * X
            / Lx
        )
        * np.sin(
            np.pi
            * Y
            / Ly
        ) ** 2

        +

        2.0
        * (
            np.pi
            / Ly
        ) ** 2
        * np.sin(
            np.pi
            * X
            / Lx
        ) ** 2
        * np.cos(
            2.0
            * np.pi
            * Y
            / Ly
        )
    )

    return (
        dx,
        dy,
        u,
        v,
        exact,
    )


def test_bounded_vorticity_second_order():
    """Bounded C-grid vorticity should converge at second order."""

    errors = []

    for n in (
        24,
        48,
        96,
    ):

        (
            dx,
            dy,
            u,
            v,
            exact,
        ) = _velocity(n)

        numerical = (
            op.relative_vorticity(
                u,
                v,
                dx,
                dy,
            )
        )

        errors.append(
            l2(
                numerical
                - exact
            )
        )

    assert (
        errors[0]
        / errors[1]
        > 3.0
    )

    assert (
        errors[1]
        / errors[2]
        > 3.0
    )


def test_jacobian_source_and_epsilon_weighted_pv():
    """Check Jacobian, PV source, and epsilon-weighted PV definitions."""

    n = 64

    (
        Lx,
        Ly,
        dx,
        dy,
        x,
        y,
        _,
        _,
    ) = grid(n)

    X, Y = np.meshgrid(
        x,
        y,
        indexing="ij",
    )

    C = 1.0

    D = (
        1.2
        + 0.05
        * np.sin(
            np.pi
            * X
            / Lx
        )
        * np.sin(
            np.pi
            * Y
            / Ly
        )
    )

    theta = (
        C
        + 0.1
        * np.sin(
            np.pi
            * X
            / Lx
        )
        * np.sin(
            2.0
            * np.pi
            * Y
            / Ly
        )
    )

    jacobian = (
        op.signed_jacobian(
            D,
            theta,
            dx,
            dy,
            C,
        )
    )

    source = op.pv_source(
        jacobian,
        D,
    )

    # -------------------------------------------------------------
    # Authoritative PV source:
    #
    #     S_q = J(D,theta)/(2D).
    # -------------------------------------------------------------

    assert np.allclose(
        source,
        jacobian
        / (
            2.0 * D
        ),
    )

    # -------------------------------------------------------------
    # Epsilon-weighted total vorticity and PV.
    # -------------------------------------------------------------

    zeta = np.sin(
        X
    )

    total = (
        op.total_vorticity(
            zeta,
            1.0,
            0.1,
        )
    )

    q = (
        op.potential_vorticity(
            total,
            D,
        )
    )

    assert np.array_equal(
        total,
        1.0
        + 0.1 * zeta,
    )

    assert np.allclose(
        q,
        (
            1.0
            + 0.1 * zeta
        )
        / D,
    )

    # -------------------------------------------------------------
    # Explicitly reject the incorrect f0 + zeta definition.
    # -------------------------------------------------------------

    assert not np.allclose(
        total,
        1.0
        + zeta,
    )


def test_material_advection_no_opposite_wall_leakage():
    """PV advection at the west wall must not use east-wall q values."""

    n = 32

    (
        Lx,
        Ly,
        dx,
        dy,
        x,
        y,
        xu,
        yv,
    ) = grid(n)

    X, Y = np.meshgrid(
        x,
        y,
        indexing="ij",
    )

    q = (
        np.exp(
            0.2 * X
        )
        + 0.1 * Y**3
    )

    (
        _,
        _,
        u,
        v,
        _,
    ) = _velocity(n)

    u, v = (
        op.enforce_impermeability(
            u,
            v,
        )
    )

    original = (
        op.material_advection(
            q,
            u,
            v,
            dx,
            dy,
        )
    )

    modified_q = q.copy()

    modified_q[
        -1,
        :,
    ] += 1.0e8

    modified = (
        op.material_advection(
            modified_q,
            u,
            v,
            dx,
            dy,
        )
    )

    # -------------------------------------------------------------
    # Changing the east-most q column must not alter the west-most
    # material-advection values.
    # -------------------------------------------------------------

    assert np.array_equal(
        original[
            0,
            :,
        ],
        modified[
            0,
            :,
        ],
    )


def test_angle_undefined_and_range():
    """Check misalignment-angle range and undefined-gradient handling."""

    n = 48

    (
        Lx,
        Ly,
        dx,
        dy,
        x,
        y,
        _,
        _,
    ) = grid(n)

    X, Y = np.meshgrid(
        x,
        y,
        indexing="ij",
    )

    D = (
        1.0
        + 0.1
        * np.sin(
            np.pi
            * X
            / Lx
        )
        * np.sin(
            np.pi
            * Y
            / Ly
        )
    )

    # -------------------------------------------------------------
    # theta is an affine function of D, so their gradients are
    # parallel wherever they are defined.
    #
    # The geometric theta trace is 1.
    # -------------------------------------------------------------

    theta = (
        2.0 * D
        - 1.0
    )

    angle = (
        op.misalignment_angle(
            D,
            theta,
            dx,
            dy,
            theta_trace=1.0,
        )
    )

    finite = angle[
        np.isfinite(
            angle
        )
    ]

    assert finite.size > 0

    assert np.all(
        finite >= 0.0
    )

    assert np.all(
        finite <= np.pi
    )

    # -------------------------------------------------------------
    # arccos is ill-conditioned extremely close to exact alignment,
    # so use a realistic numerical tolerance.
    # -------------------------------------------------------------

    assert np.nanmax(
        finite
    ) < 1.0e-3

    # -------------------------------------------------------------
    # A spatially constant theta has no defined gradient direction,
    # so the misalignment angle should be NaN everywhere.
    # -------------------------------------------------------------

    constant_theta = np.ones_like(
        D
    )

    undefined_angle = (
        op.misalignment_angle(
            D,
            constant_theta,
            dx,
            dy,
            theta_trace=1.0,
        )
    )

    assert np.isnan(
        undefined_angle
    ).all()

