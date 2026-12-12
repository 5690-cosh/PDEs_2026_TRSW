
"""
Implementation-dependent tests for the revised bounded solid-wall TRSW
gradient and energy diagnostics.

These tests verify the new diagnostic/output additions without changing
the frozen mathematical design.

They test

    - generic bounded gradients for D,
    - fixed-connected-trace bounded gradients for theta,
    - gradient-magnitude identities,
    - signed Jacobian consistency,
    - adjacent-face C-grid velocity centring,
    - frozen-design kinetic energy,
    - frozen-design thermal/potential energy,
    - total-energy decomposition.

The frozen independent pre-implementation benchmark files must remain
unchanged.
"""

import numpy as np

import diagnostics as dg
import parameters as p

from solid_wall_operators import (
    scalar_gradient,
    scalar_gradient_with_trace,
    u_to_center,
    v_to_center,
)


# =====================================================================
# Gradient diagnostics
# =====================================================================


def test_gradient_fields_match_frozen_operators():
    """
    Verify that the saved diagnostic gradients use the authoritative
    bounded operators.

    D must use

        scalar_gradient()

    while theta must use

        scalar_gradient_with_trace(..., C_theta).

    The test also verifies

        |grad D| =
            sqrt(D_x**2 + D_y**2)

    and

        |grad theta| =
            sqrt(theta_x**2 + theta_y**2).
    """

    nx = 8
    ny = 7

    dx = 0.2
    dy = 0.3


    # -----------------------------------------------------------------
    # Scalar-centre coordinates.
    # -----------------------------------------------------------------

    x = (
        (
            np.arange(
                nx,
                dtype=float,
            )
            + 0.5
        )
        * dx
    )

    y = (
        (
            np.arange(
                ny,
                dtype=float,
            )
            + 0.5
        )
        * dy
    )

    X, Y = (
        np.meshgrid(
            x,
            y,
            indexing="ij",
        )
    )


    # -----------------------------------------------------------------
    # Manufactured positive thickness field.
    # -----------------------------------------------------------------

    D = (
        1.0
        + 0.02
        * X**2
        + 0.03
        * Y
    )


    # -----------------------------------------------------------------
    # Manufactured thermal field.
    #
    # The perturbation vanishes on the geometric boundary, so the
    # connected trace remains C_theta.
    # -----------------------------------------------------------------

    Lx = (
        nx
        * dx
    )

    Ly = (
        ny
        * dy
    )

    theta = (
        p.C_theta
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


    # -----------------------------------------------------------------
    # Revised diagnostic API.
    # -----------------------------------------------------------------

    gradients = (
        dg.gradient_fields(
            D,
            theta,
            dx=dx,
            dy=dy,
            theta_trace=p.C_theta,
        )
    )


    # -----------------------------------------------------------------
    # Authoritative generic bounded D gradient.
    # -----------------------------------------------------------------

    D_x_expected, D_y_expected = (
        scalar_gradient(
            D,
            dx,
            dy,
        )
    )


    # -----------------------------------------------------------------
    # Authoritative fixed-trace theta gradient.
    # -----------------------------------------------------------------

    theta_x_expected, theta_y_expected = (
        scalar_gradient_with_trace(
            theta,
            dx,
            dy,
            p.C_theta,
        )
    )


    # -----------------------------------------------------------------
    # Component identities.
    # -----------------------------------------------------------------

    assert np.allclose(
        gradients[
            "D_x"
        ],
        D_x_expected,
    )

    assert np.allclose(
        gradients[
            "D_y"
        ],
        D_y_expected,
    )

    assert np.allclose(
        gradients[
            "theta_x"
        ],
        theta_x_expected,
    )

    assert np.allclose(
        gradients[
            "theta_y"
        ],
        theta_y_expected,
    )


    # -----------------------------------------------------------------
    # Magnitude identities.
    # -----------------------------------------------------------------

    assert np.allclose(
        gradients[
            "grad_D_magnitude"
        ],
        np.hypot(
            D_x_expected,
            D_y_expected,
        ),
    )

    assert np.allclose(
        gradients[
            "grad_theta_magnitude"
        ],
        np.hypot(
            theta_x_expected,
            theta_y_expected,
        ),
    )


# =====================================================================
# Signed Jacobian consistency
# =====================================================================


def test_signed_jacobian_uses_saved_gradient_contract():
    """
    Verify

        J(D, theta)
            =
            D_x * theta_y
            - D_y * theta_x

    using the same bounded gradient contract as the newly saved
    gradient fields.
    """

    nx = 9
    ny = 8

    dx = 0.15
    dy = 0.2


    # -----------------------------------------------------------------
    # Scalar-centre coordinates.
    # -----------------------------------------------------------------

    x = (
        (
            np.arange(
                nx,
                dtype=float,
            )
            + 0.5
        )
        * dx
    )

    y = (
        (
            np.arange(
                ny,
                dtype=float,
            )
            + 0.5
        )
        * dy
    )

    X, Y = (
        np.meshgrid(
            x,
            y,
            indexing="ij",
        )
    )


    # -----------------------------------------------------------------
    # Manufactured fields.
    # -----------------------------------------------------------------

    D = (
        1.0
        + 0.03
        * np.sin(
            np.pi
            * X
            / (
                nx
                * dx
            )
        )
        + 0.02
        * Y
    )

    theta = (
        p.C_theta
        + 0.05
        * np.sin(
            np.pi
            * X
            / (
                nx
                * dx
            )
        )
        * np.sin(
            np.pi
            * Y
            / (
                ny
                * dy
            )
        )
    )


    # -----------------------------------------------------------------
    # Gradient bundle.
    # -----------------------------------------------------------------

    gradients = (
        dg.gradient_fields(
            D,
            theta,
            dx=dx,
            dy=dy,
            theta_trace=p.C_theta,
        )
    )


    # -----------------------------------------------------------------
    # Expected Jacobian.
    # -----------------------------------------------------------------

    expected = (
        gradients[
            "D_x"
        ]
        * gradients[
            "theta_y"
        ]
        - gradients[
            "D_y"
        ]
        * gradients[
            "theta_x"
        ]
    )


    # -----------------------------------------------------------------
    # Public Jacobian diagnostic.
    # -----------------------------------------------------------------

    numerical = (
        dg.signed_jacobian(
            D,
            theta,
            dx=dx,
            dy=dy,
            theta_trace=p.C_theta,
        )
    )

    assert np.allclose(
        numerical,
        expected,
    )


# =====================================================================
# Fixed connected thermal trace
# =====================================================================


def test_theta_gradient_uses_connected_trace():
    """
    Verify that changing the supplied geometric thermal trace changes
    the boundary-adjacent theta derivative.

    This protects the distinction between

        generic bounded D derivatives

    and

        fixed-trace theta derivatives.

    The test does not project or overwrite cell-centred theta.
    """

    nx = 8
    ny = 7

    dx = 0.2
    dy = 0.25


    # -----------------------------------------------------------------
    # Nonuniform scalar-centred theta field.
    # -----------------------------------------------------------------

    theta = np.full(
        (
            nx,
            ny,
        ),
        p.C_theta,
        dtype=float,
    )

    theta[
        0,
        :
    ] += 0.02

    theta[
        -1,
        :
    ] -= 0.01


    # -----------------------------------------------------------------
    # Gradient using the authoritative trace.
    # -----------------------------------------------------------------

    theta_x_reference, theta_y_reference = (
        dg.thermal_scalar_gradient(
            theta,
            trace=p.C_theta,
            dx=dx,
            dy=dy,
        )
    )


    # -----------------------------------------------------------------
    # Gradient using a deliberately different trace.
    # -----------------------------------------------------------------

    alternative_trace = (
        p.C_theta
        + 0.1
    )

    theta_x_alternative, theta_y_alternative = (
        dg.thermal_scalar_gradient(
            theta,
            trace=alternative_trace,
            dx=dx,
            dy=dy,
        )
    )


    # -----------------------------------------------------------------
    # Boundary-adjacent derivatives must respond to the geometric
    # trace.
    # -----------------------------------------------------------------

    assert not np.allclose(
        theta_x_reference[
            0,
            :
        ],
        theta_x_alternative[
            0,
            :
        ],
    )

    assert not np.allclose(
        theta_x_reference[
            -1,
            :
        ],
        theta_x_alternative[
            -1,
            :
        ],
    )

    assert not np.allclose(
        theta_y_reference[
            :,
            0
        ],
        theta_y_alternative[
            :,
            0
        ],
    )

    assert not np.allclose(
        theta_y_reference[
            :,
            -1
        ],
        theta_y_alternative[
            :,
            -1
        ],
    )


# =====================================================================
# Energy decomposition
# =====================================================================


def test_energy_decomposition_and_adjacent_face_centring():
    """
    Verify the frozen-design energy diagnostic.

    The authoritative definition is

        E =
            1/2 integral [
                epsilon * D * (u_c**2 + v_c**2)
                + gamma**2 * D**2
            ] dA.

    The test verifies

        E =
            E_K + E_T

    and confirms that u_c and v_c are obtained from adjacent bounded
    C-grid faces.
    """

    nx = 6
    ny = 5

    dx = 0.25
    dy = 0.4

    epsilon = 0.1


    # -----------------------------------------------------------------
    # Manufactured staggered velocity fields.
    # -----------------------------------------------------------------

    u = (
        np.arange(
            (
                nx + 1
            )
            * ny,
            dtype=float,
        )
        .reshape(
            nx + 1,
            ny,
        )
        / 100.0
    )

    v = (
        np.arange(
            nx
            * (
                ny + 1
            ),
            dtype=float,
        )
        .reshape(
            nx,
            ny + 1,
        )
        / 120.0
    )


    # -----------------------------------------------------------------
    # Positive thickness.
    # -----------------------------------------------------------------

    D = (
        1.0
        + 0.01
        * np.arange(
            nx
            * ny,
            dtype=float,
        )
        .reshape(
            nx,
            ny,
        )
    )


    # -----------------------------------------------------------------
    # Positive thermal variable.
    # -----------------------------------------------------------------

    gamma = np.full(
        (
            nx,
            ny,
        ),
        1.2,
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Revised energy diagnostic.
    # -----------------------------------------------------------------

    energy = (
        dg.energy_components(
            u,
            v,
            D,
            gamma,
            dx=dx,
            dy=dy,
            epsilon=epsilon,
        )
    )


    # -----------------------------------------------------------------
    # Authoritative adjacent-face centring.
    # -----------------------------------------------------------------

    u_center = (
        u_to_center(
            u
        )
    )

    v_center = (
        v_to_center(
            v
        )
    )


    # -----------------------------------------------------------------
    # Expected kinetic contribution.
    # -----------------------------------------------------------------

    expected_kinetic = (
        0.5
        * epsilon
        * np.sum(
            D
            * (
                u_center**2
                + v_center**2
            )
        )
        * dx
        * dy
    )


    # -----------------------------------------------------------------
    # Expected thermal/potential contribution.
    # -----------------------------------------------------------------

    expected_thermal = (
        0.5
        * np.sum(
            gamma**2
            * D**2
        )
        * dx
        * dy
    )


    # -----------------------------------------------------------------
    # Expected total.
    # -----------------------------------------------------------------

    expected_total = (
        expected_kinetic
        + expected_thermal
    )


    # -----------------------------------------------------------------
    # Component identities.
    # -----------------------------------------------------------------

    assert np.isclose(
        energy[
            "energy_kinetic"
        ],
        expected_kinetic,
    )

    assert np.isclose(
        energy[
            "energy_thermal"
        ],
        expected_thermal,
    )

    assert np.isclose(
        energy[
            "energy_total"
        ],
        expected_total,
    )


    # -----------------------------------------------------------------
    # Exact decomposition identity.
    # -----------------------------------------------------------------

    assert np.isclose(
        energy[
            "energy_total"
        ],
        energy[
            "energy_kinetic"
        ]
        + energy[
            "energy_thermal"
        ],
    )


# =====================================================================
# Resting-state energy
# =====================================================================


def test_resting_state_energy_has_zero_kinetic_component():
    """
    Verify that a resting state has exactly zero kinetic contribution.

    The thermal/potential contribution remains finite and positive.
    """

    nx = 7
    ny = 6

    dx = 0.2
    dy = 0.3


    # -----------------------------------------------------------------
    # Resting bounded velocity.
    # -----------------------------------------------------------------

    u = np.zeros(
        (
            nx + 1,
            ny,
        ),
        dtype=float,
    )

    v = np.zeros(
        (
            nx,
            ny + 1,
        ),
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Constant positive thickness and gamma.
    # -----------------------------------------------------------------

    D = np.ones(
        (
            nx,
            ny,
        ),
        dtype=float,
    )

    gamma = np.full(
        (
            nx,
            ny,
        ),
        p.C_gamma,
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Energy.
    # -----------------------------------------------------------------

    energy = (
        dg.energy_components(
            u,
            v,
            D,
            gamma,
            dx=dx,
            dy=dy,
            epsilon=p.epsilon,
        )
    )


    # -----------------------------------------------------------------
    # Resting kinetic contribution.
    # -----------------------------------------------------------------

    assert energy[
        "energy_kinetic"
    ] == 0.0


    # -----------------------------------------------------------------
    # Thermal contribution must be positive.
    # -----------------------------------------------------------------

    assert energy[
        "energy_thermal"
    ] > 0.0


    # -----------------------------------------------------------------
    # Therefore total equals thermal exactly for this state.
    # -----------------------------------------------------------------

    assert np.isclose(
        energy[
            "energy_total"
        ],
        energy[
            "energy_thermal"
        ],
    )


# =====================================================================
# Frozen signed circulation diagnostics
# =====================================================================


def test_circulation_components_mixed_sign_and_cell_area_scaling():
    zeta = np.array([[2.0, -1.0], [0.0, -3.0]])
    result = dg.circulation_components(zeta, dx=0.5, dy=2.0)
    assert result["circulation_positive"] == 2.0
    assert result["circulation_negative"] == -4.0
    assert result["circulation_net"] == -2.0
    assert result["circulation_net"] == (
        result["circulation_positive"] + result["circulation_negative"]
    )


def test_circulation_components_positive_negative_and_zero_fields():
    positive = np.array([[1.0, 2.0], [3.0, 4.0]])
    pos = dg.circulation_components(positive, dx=0.25, dy=0.5)
    assert np.isclose(pos["circulation_positive"], 1.25)
    assert pos["circulation_negative"] == 0.0
    assert pos["circulation_net"] == pos["circulation_positive"]

    negative = -positive
    neg = dg.circulation_components(negative, dx=0.25, dy=0.5)
    assert neg["circulation_positive"] == 0.0
    assert np.isclose(neg["circulation_negative"], -1.25)
    assert neg["circulation_net"] == neg["circulation_negative"]

    zero = dg.circulation_components(np.zeros((3, 4)), dx=0.4, dy=0.6)
    assert zero == {
        "circulation_positive": 0.0,
        "circulation_negative": 0.0,
        "circulation_net": 0.0,
    }


def test_scalar_metrics_uses_frozen_circulation_components():
    zeta = np.array([[4.0, -2.0], [-1.0, 0.5]])
    jacobian = np.zeros_like(zeta)
    source = np.zeros_like(zeta)
    expected = dg.circulation_components(zeta, dx=0.3, dy=0.7)
    metrics = dg.scalar_metrics(
        jacobian, zeta, source, dx=0.3, dy=0.7
    )
    for name, value in expected.items():
        assert np.isclose(metrics[name], value, rtol=0.0, atol=0.0)
    assert metrics["circulation_positive"] >= 0.0
    assert metrics["circulation_negative"] <= 0.0
