"""
Implementation-dependent adapter tests for solid_wall_operators.py.

These tests are separate from the frozen independent pre-implementation
benchmark.

They test the implemented bounded operators against mathematical
properties required by the frozen solid-wall TRSW specification.

The independent files

    test_solid_wall_operators.py

and

    test_solid_wall_preimplementation_validation.py

must remain unchanged.
"""

import numpy as np

import solid_wall_operators as op


# =====================================================================
# Fixed-trace scalar derivative
# =====================================================================


def test_no_wrap_and_trace_gradient():
    """
    Check the fixed-trace derivative against a manufactured field.

    Also verify that changing the opposite wall does not affect the
    west-wall derivative.
    """

    n = 32

    length = 2.0

    spacing = (
        length
        / n
    )

    x = (
        (
            np.arange(
                n,
                dtype=float,
            )
            + 0.5
        )
        * spacing
    )

    X, Y = np.meshgrid(
        x,
        x,
        indexing="ij",
    )

    trace = 1.2

    field = (
        trace
        + 0.1
        * np.sin(
            np.pi
            * X
            / length
        )
        * np.sin(
            np.pi
            * Y
            / length
        )
    )


    # -----------------------------------------------------------------
    # Numerical fixed-trace gradient.
    # -----------------------------------------------------------------

    field_x, field_y = (
        op.scalar_gradient_with_trace(
            field,
            spacing,
            spacing,
            trace,
        )
    )


    # -----------------------------------------------------------------
    # Analytic x derivative.
    # -----------------------------------------------------------------

    exact_x = (
        0.1
        * np.pi
        / length
        * np.cos(
            np.pi
            * X
            / length
        )
        * np.sin(
            np.pi
            * Y
            / length
        )
    )


    # -----------------------------------------------------------------
    # RMS error.
    # -----------------------------------------------------------------

    error = np.sqrt(
        np.mean(
            (
                field_x
                - exact_x
            ) ** 2
        )
    )

    assert error < 2.0e-3


    # -----------------------------------------------------------------
    # Opposite-wall independence.
    #
    # Perturb the east-most scalar column by an enormous amount.
    #
    # The west-wall derivative must remain bitwise unchanged because
    # the bounded west-wall stencil uses only the connected trace and
    # same-side local scalar values.
    # -----------------------------------------------------------------

    perturbed = (
        field.copy()
    )

    perturbed[
        -1,
        :,
    ] += 1.0e9

    perturbed_x, _ = (
        op.scalar_gradient_with_trace(
            perturbed,
            spacing,
            spacing,
            trace,
        )
    )

    assert np.array_equal(
        field_x[
            0,
            :,
        ],
        perturbed_x[
            0,
            :,
        ],
    )


# =====================================================================
# Exact impermeability and cross-velocity interpolation
# =====================================================================


def test_active_cross_velocity_and_walls():
    """
    Check exact wall-normal constraints and active-face interpolation.
    """

    nx = 8
    ny = 7


    # -----------------------------------------------------------------
    # Uniform velocity fields.
    # -----------------------------------------------------------------

    u = np.ones(
        (
            nx + 1,
            ny,
        ),
        dtype=float,
    )

    v = np.ones(
        (
            nx,
            ny + 1,
        ),
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Enforce exact impermeability.
    # -----------------------------------------------------------------

    u, v = (
        op.enforce_impermeability(
            u,
            v,
        )
    )


    # -----------------------------------------------------------------
    # Wall-normal velocity must be exactly zero.
    # -----------------------------------------------------------------

    assert np.array_equal(
        u[
            [
                0,
                -1,
            ],
            :,
        ],
        np.zeros_like(
            u[
                [
                    0,
                    -1,
                ],
                :,
            ]
        ),
    )

    assert np.array_equal(
        v[
            :,
            [
                0,
                -1,
            ],
        ],
        np.zeros_like(
            v[
                :,
                [
                    0,
                    -1,
                ],
            ]
        ),
    )


    # -----------------------------------------------------------------
    # Four-point v-to-u interpolation.
    #
    # Away from the south/north influence of the constrained v faces,
    # a uniform unit field must remain exactly one.
    # -----------------------------------------------------------------

    v_at_u = (
        op.v_to_u(
            v
        )
    )

    assert np.allclose(
        v_at_u[
            1:-1,
            1:-1,
        ],
        1.0,
    )


    # -----------------------------------------------------------------
    # Constrained west/east u-face entries are unused placeholders.
    # -----------------------------------------------------------------

    assert np.array_equal(
        v_at_u[
            [
                0,
                -1,
            ],
            :,
        ],
        np.zeros_like(
            v_at_u[
                [
                    0,
                    -1,
                ],
                :,
            ]
        ),
    )


# =====================================================================
# Conservative flux telescoping
# =====================================================================


def test_mass_telescoping():
    """
    Check the exact finite-volume telescoping identity.

    Arbitrary interior face fluxes are used.

    Physical wall-normal fluxes are set exactly to zero.

    The domain integral of the discrete divergence must therefore vanish
    to floating-point roundoff.
    """

    random_generator = (
        np.random.default_rng(
            2
        )
    )

    nx = 11
    ny = 9

    dx = 0.2
    dy = 0.3


    # -----------------------------------------------------------------
    # Arbitrary face fluxes.
    # -----------------------------------------------------------------

    flux_x = (
        random_generator.normal(
            size=(
                nx + 1,
                ny,
            )
        )
    )

    flux_y = (
        random_generator.normal(
            size=(
                nx,
                ny + 1,
            )
        )
    )


    # -----------------------------------------------------------------
    # Exact zero physical wall flux.
    # -----------------------------------------------------------------

    flux_x[
        [
            0,
            -1,
        ],
        :,
    ] = 0.0

    flux_y[
        :,
        [
            0,
            -1,
        ],
    ] = 0.0


    # -----------------------------------------------------------------
    # Conservative divergence.
    # -----------------------------------------------------------------

    divergence = (
        op.flux_divergence(
            flux_x,
            flux_y,
            dx,
            dy,
        )
    )


    # -----------------------------------------------------------------
    # Domain-integrated divergence.
    # -----------------------------------------------------------------

    integrated_divergence = (
        np.sum(
            divergence
        )
        * dx
        * dy
    )

    assert abs(
        integrated_divergence
    ) < 1.0e-12


# =====================================================================
# Epsilon-weighted PV and theoretical source
# =====================================================================


def test_epsilon_pv_and_source():
    """
    Protect the authoritative PV definitions.

    total_vorticity =
        f0 + epsilon * zeta

    q =
        total_vorticity / D

    pv_source =
        J / (2 D)
    """

    zeta = np.array(
        [
            [
                1.0,
                -2.0,
            ],
        ],
        dtype=float,
    )

    D = np.array(
        [
            [
                2.0,
                3.0,
            ],
        ],
        dtype=float,
    )

    f0 = 1.0
    epsilon = 0.1


    # -----------------------------------------------------------------
    # Total vorticity.
    # -----------------------------------------------------------------

    total = (
        op.total_vorticity(
            zeta,
            f0,
            epsilon,
        )
    )

    expected_total = (
        f0
        + epsilon
        * zeta
    )

    assert np.array_equal(
        total,
        expected_total,
    )


    # -----------------------------------------------------------------
    # Potential vorticity.
    # -----------------------------------------------------------------

    q = (
        op.potential_vorticity(
            total,
            D,
        )
    )

    assert np.allclose(
        q,
        total
        / D,
    )


    # -----------------------------------------------------------------
    # Theoretical PV source.
    # -----------------------------------------------------------------

    jacobian = np.array(
        [
            [
                0.4,
                -0.2,
            ],
        ],
        dtype=float,
    )

    source = (
        op.pv_source(
            jacobian,
            D,
        )
    )

    assert np.allclose(
        source,
        jacobian
        / (
            2.0
            * D
        ),
    )


# =====================================================================
# Bounded corner-vorticity convergence
# =====================================================================


def test_bounded_vorticity_streamfunction_convergence():
    """
    Check second-order convergence of the bounded vorticity operator.

    A smooth impermeable velocity field is generated from a
    streamfunction-like manufactured field.

    The velocity components are

        u =
            -(pi / Ly)
            * sin(pi*x/Lx)**2
            * sin(2*pi*y/Ly)

        v =
            +(pi / Lx)
            * sin(2*pi*x/Lx)
            * sin(pi*y/Ly)**2

    These satisfy exact wall-normal impermeability:

        u = 0

    on west/east walls and

        v = 0

    on south/north walls.

    The analytic relative vorticity is compared with the implemented
    native-corner-plus-centre-reconstruction operator.
    """

    errors = []


    # -----------------------------------------------------------------
    # Grid refinement sequence.
    # -----------------------------------------------------------------

    for n in (
        24,
        48,
        96,
    ):

        Lx = 2.0
        Ly = 1.5

        dx = (
            Lx
            / n
        )

        dy = (
            Ly
            / n
        )


        # -------------------------------------------------------------
        # Scalar-centre coordinates.
        # -------------------------------------------------------------

        x = (
            (
                np.arange(
                    n,
                    dtype=float,
                )
                + 0.5
            )
            * dx
        )

        y = (
            (
                np.arange(
                    n,
                    dtype=float,
                )
                + 0.5
            )
            * dy
        )


        # -------------------------------------------------------------
        # u-face and v-face coordinates.
        # -------------------------------------------------------------

        x_u = (
            np.arange(
                n + 1,
                dtype=float,
            )
            * dx
        )

        y_v = (
            np.arange(
                n + 1,
                dtype=float,
            )
            * dy
        )


        # -------------------------------------------------------------
        # Native u grid.
        # -------------------------------------------------------------

        X_u, Y_u = (
            np.meshgrid(
                x_u,
                y,
                indexing="ij",
            )
        )


        # -------------------------------------------------------------
        # Native v grid.
        # -------------------------------------------------------------

        X_v, Y_v = (
            np.meshgrid(
                x,
                y_v,
                indexing="ij",
            )
        )


        # -------------------------------------------------------------
        # Scalar grid.
        # -------------------------------------------------------------

        X, Y = (
            np.meshgrid(
                x,
                y,
                indexing="ij",
            )
        )


        # -------------------------------------------------------------
        # Manufactured bounded velocity.
        # -------------------------------------------------------------

        u = (
            -(
                np.pi
                / Ly
            )
            * np.sin(
                np.pi
                * X_u
                / Lx
            ) ** 2
            * np.sin(
                2.0
                * np.pi
                * Y_u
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
                * X_v
                / Lx
            )
            * np.sin(
                np.pi
                * Y_v
                / Ly
            ) ** 2
        )


        # -------------------------------------------------------------
        # Analytic scalar-centred relative vorticity.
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
            + 2.0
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


        # -------------------------------------------------------------
        # Numerical bounded vorticity.
        # -------------------------------------------------------------

        numerical = (
            op.relative_vorticity(
                u,
                v,
                dx,
                dy,
            )
        )


        # -------------------------------------------------------------
        # RMS error.
        # -------------------------------------------------------------

        error = np.sqrt(
            np.mean(
                (
                    numerical
                    - exact
                ) ** 2
            )
        )

        errors.append(
            error
        )


    # -----------------------------------------------------------------
    # Second-order refinement should reduce the error by approximately
    # a factor of four.
    #
    # A threshold of three leaves margin for finite-resolution boundary
    # effects while still rejecting first-order behaviour.
    # -----------------------------------------------------------------

    assert (
        errors[
            0
        ]
        / errors[
            1
        ]
        > 3.0
    )

    assert (
        errors[
            1
        ]
        / errors[
            2
        ]
        > 3.0
    )


