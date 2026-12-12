
"""
Implementation-dependent tests for the revised bounded solid-wall TRSW
visualisation module.

These tests verify the new visualisation contracts without changing the
frozen mathematical or numerical design.

They test

    - 3-D surface-mode field restrictions,
    - circulation/quiver background-field restrictions,
    - scalar-centred velocity reconstruction from adjacent bounded
      C-grid faces,
    - zero-centred diverging normalization for the signed
      thickness-buoyancy Jacobian.

The frozen independent pre-implementation benchmark files must remain
unchanged.
"""

import numpy as np
import pytest

from matplotlib.colors import TwoSlopeNorm

import visualise as vz


# =====================================================================
# 3-D surface-mode field restrictions
# =====================================================================


def test_surface_field_restrictions():
    """
    Verify that standalone 3-D surface plotting is restricted to

        xi
        D
        theta.

    These are the three explicitly approved surface fields.
    """

    allowed_fields = (
        "xi",
        "D",
        "theta",
    )


    # -----------------------------------------------------------------
    # Approved fields must be accepted.
    # -----------------------------------------------------------------

    for name in allowed_fields:

        assert (
            vz.validate_surface_field(
                name
            )
            == name
        )


    # -----------------------------------------------------------------
    # Other scalar diagnostics must not silently become surface-mode
    # fields.
    # -----------------------------------------------------------------

    rejected_fields = (
        "relative_vorticity",
        "signed_jacobian",
        "potential_vorticity",
        "grad_D_magnitude",
        "grad_theta_magnitude",
    )

    for name in rejected_fields:

        with pytest.raises(
            ValueError
        ):

            vz.validate_surface_field(
                name
            )


# =====================================================================
# Quiver-mode background restrictions
# =====================================================================


def test_quiver_field_restrictions():
    """
    Verify that circulation/quiver mode accepts exactly the approved
    scalar backgrounds

        xi
        D
        relative_vorticity.
    """

    allowed_fields = (
        "xi",
        "D",
        "relative_vorticity",
    )


    # -----------------------------------------------------------------
    # Approved backgrounds must be accepted.
    # -----------------------------------------------------------------

    for name in allowed_fields:

        assert (
            vz.validate_quiver_field(
                name
            )
            == name
        )


    # -----------------------------------------------------------------
    # Other fields must not silently become quiver backgrounds.
    # -----------------------------------------------------------------

    rejected_fields = (
        "theta",
        "signed_jacobian",
        "potential_vorticity",
        "grad_D_magnitude",
        "grad_theta_magnitude",
    )

    for name in rejected_fields:

        with pytest.raises(
            ValueError
        ):

            vz.validate_quiver_field(
                name
            )


# =====================================================================
# Scalar-centred velocity reconstruction
# =====================================================================


def test_bounded_velocity_centring():
    """
    Verify that the visualiser reconstructs scalar-centred velocity
    using only adjacent bounded C-grid faces.

    For NetCDF ordering,

        u:
            (time, y, x_u)

        v:
            (time, y_v, x)

    the required scalar-centred velocities are

        u_c =
            0.5
            * (
                u[:, :, :-1]
                + u[:, :, 1:]
            )

    and

        v_c =
            0.5
            * (
                v[:, :-1, :]
                + v[:, 1:, :]
            ).

    No periodic roll or opposite-wall interpolation is permitted.
    """

    nt = 2
    nx = 4
    ny = 3


    # -----------------------------------------------------------------
    # Manufactured staggered u history.
    # -----------------------------------------------------------------

    u = (
        np.arange(
            nt
            * ny
            * (
                nx + 1
            ),
            dtype=float,
        )
        .reshape(
            nt,
            ny,
            nx + 1,
        )
    )


    # -----------------------------------------------------------------
    # Manufactured staggered v history.
    # -----------------------------------------------------------------

    v = (
        np.arange(
            nt
            * (
                ny + 1
            )
            * nx,
            dtype=float,
        )
        .reshape(
            nt,
            ny + 1,
            nx,
        )
    )


    # -----------------------------------------------------------------
    # Visualiser reconstruction.
    # -----------------------------------------------------------------

    u_center, v_center = (
        vz.velocity_at_cell_centres(
            u,
            v,
        )
    )


    # -----------------------------------------------------------------
    # Expected adjacent-face averages.
    # -----------------------------------------------------------------

    expected_u_center = (
        0.5
        * (
            u[
                :,
                :,
                :-1,
            ]
            + u[
                :,
                :,
                1:,
            ]
        )
    )

    expected_v_center = (
        0.5
        * (
            v[
                :,
                :-1,
                :,
            ]
            + v[
                :,
                1:,
                :,
            ]
        )
    )


    # -----------------------------------------------------------------
    # Scalar-grid shape.
    # -----------------------------------------------------------------

    assert (
        u_center.shape
        == (
            nt,
            ny,
            nx,
        )
    )

    assert (
        v_center.shape
        == (
            nt,
            ny,
            nx,
        )
    )


    # -----------------------------------------------------------------
    # Exact adjacent-face reconstruction.
    # -----------------------------------------------------------------

    assert np.array_equal(
        u_center,
        expected_u_center,
    )

    assert np.array_equal(
        v_center,
        expected_v_center,
    )


# =====================================================================
# No opposite-wall contamination in velocity centring
# =====================================================================


def test_velocity_centring_has_no_opposite_wall_wrap():
    """
    Verify that changing the east wall u value cannot affect the
    western-most scalar-centred u value.

    Likewise, changing the north wall v value cannot affect the
    southern-most scalar-centred v value.

    This protects the bounded-grid interpretation against accidental
    periodic reconstruction.
    """

    nt = 1
    nx = 6
    ny = 5


    # -----------------------------------------------------------------
    # Baseline staggered velocity histories.
    # -----------------------------------------------------------------

    u = np.ones(
        (
            nt,
            ny,
            nx + 1,
        ),
        dtype=float,
    )

    v = np.ones(
        (
            nt,
            ny + 1,
            nx,
        ),
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Baseline centred velocities.
    # -----------------------------------------------------------------

    u_center, v_center = (
        vz.velocity_at_cell_centres(
            u,
            v,
        )
    )


    # -----------------------------------------------------------------
    # Perturb only the opposite physical walls.
    # -----------------------------------------------------------------

    u_perturbed = (
        u.copy()
    )

    v_perturbed = (
        v.copy()
    )

    u_perturbed[
        :,
        :,
        -1,
    ] += 1.0e9

    v_perturbed[
        :,
        -1,
        :,
    ] += 1.0e9


    # -----------------------------------------------------------------
    # Reconstruct again.
    # -----------------------------------------------------------------

    (
        u_center_perturbed,
        v_center_perturbed,
    ) = (
        vz.velocity_at_cell_centres(
            u_perturbed,
            v_perturbed,
        )
    )


    # -----------------------------------------------------------------
    # Western-most scalar-centred u must be unchanged.
    # -----------------------------------------------------------------

    assert np.array_equal(
        u_center[
            :,
            :,
            0,
        ],
        u_center_perturbed[
            :,
            :,
            0,
        ],
    )


    # -----------------------------------------------------------------
    # Southern-most scalar-centred v must be unchanged.
    # -----------------------------------------------------------------

    assert np.array_equal(
        v_center[
            :,
            0,
            :,
        ],
        v_center_perturbed[
            :,
            0,
            :,
        ],
    )


# =====================================================================
# Signed Jacobian colour normalization
# =====================================================================


def test_signed_jacobian_uses_zero_centred_diverging_norm():
    """
    Verify that the signed thickness-buoyancy Jacobian uses a
    zero-centred diverging colour normalization.

    The colour limits must be symmetric about zero so that positive and
    negative Jacobian values are visually comparable.
    """

    jacobian = np.array(
        [
            [
                -2.0,
                -0.5,
                0.0,
                1.0,
            ],
            [
                -1.5,
                0.25,
                0.75,
                1.25,
            ],
        ],
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Request the visualisation normalization.
    # -----------------------------------------------------------------

    normalization, colormap = (
        vz._field_norm(
            "signed_jacobian",
            jacobian,
        )
    )


    # -----------------------------------------------------------------
    # Must use a zero-centred diverging normalization.
    # -----------------------------------------------------------------

    assert isinstance(
        normalization,
        TwoSlopeNorm,
    )

    assert (
        normalization.vcenter
        == 0.0
    )


    # -----------------------------------------------------------------
    # Limits must be symmetric about zero.
    # -----------------------------------------------------------------

    assert np.isclose(
        abs(
            normalization.vmin
        ),
        abs(
            normalization.vmax
        ),
    )


    # -----------------------------------------------------------------
    # The larger absolute field magnitude is 2.
    # -----------------------------------------------------------------

    assert np.isclose(
        normalization.vmin,
        -2.0,
    )

    assert np.isclose(
        normalization.vmax,
        2.0,
    )


    # -----------------------------------------------------------------
    # Signed fields use the diverging colour map.
    # -----------------------------------------------------------------

    assert (
        colormap
        == "RdBu_r"
    )


# =====================================================================
# Signed Jacobian remains zero-centred for one-signed data
# =====================================================================


def test_signed_jacobian_zero_centred_for_positive_only_data():
    """
    A signed diagnostic must retain a zero-centred diverging scale even
    if one particular dataset contains only positive values.

    This prevents the physical sign convention from changing according
    to the current realization.
    """

    jacobian = np.array(
        [
            [
                0.1,
                0.5,
                1.0,
            ],
            [
                0.2,
                0.7,
                1.5,
            ],
        ],
        dtype=float,
    )

    normalization, colormap = (
        vz._field_norm(
            "signed_jacobian",
            jacobian,
        )
    )

    assert isinstance(
        normalization,
        TwoSlopeNorm,
    )

    assert (
        normalization.vcenter
        == 0.0
    )

    assert np.isclose(
        normalization.vmin,
        -1.5,
    )

    assert np.isclose(
        normalization.vmax,
        1.5,
    )

    assert (
        colormap
        == "RdBu_r"
    )


# =====================================================================
# Invalid staggered velocity shapes
# =====================================================================


def test_velocity_centring_rejects_incompatible_shapes():
    """
    Verify that malformed staggered velocity histories are rejected
    rather than silently interpolated.
    """

    nt = 2
    nx = 5
    ny = 4


    # -----------------------------------------------------------------
    # Correct u shape.
    # -----------------------------------------------------------------

    u = np.zeros(
        (
            nt,
            ny,
            nx + 1,
        ),
        dtype=float,
    )


    # -----------------------------------------------------------------
    # Deliberately incorrect v shape.
    #
    # Correct would be
    #
    #     (nt, ny + 1, nx).
    # -----------------------------------------------------------------

    v = np.zeros(
        (
            nt,
            ny + 2,
            nx,
        ),
        dtype=float,
    )

    with pytest.raises(
        ValueError
    ):

        vz.velocity_at_cell_centres(
            u,
            v,
        )



# =====================================================================
# Frozen circulation time-series visualization contract
# =====================================================================


def _manufactured_time_series_fields(time):
    """Return complete scalar-series input for ``plot_time_series``."""
    n = len(time)
    zeros = np.zeros(n, dtype=float)
    ones = np.ones(n, dtype=float)
    fields = {name: zeros.copy() for name in vz.TIME_SERIES_FIELDS}
    fields["energy_kinetic"] = ones.copy()
    fields["energy_thermal"] = 2.0 * ones
    fields["energy_total"] = 3.0 * ones
    fields["circulation_positive"] = np.array([0.0, 1.0, 2.0, 3.0])[:n]
    fields["circulation_negative"] = -np.array([0.0, 0.5, 1.0, 1.5])[:n]
    fields["circulation_net"] = (
        fields["circulation_positive"] + fields["circulation_negative"]
    )
    return fields


def test_timeseries_field_contract_includes_frozen_circulation():
    """The visualizer must request all three saved circulation series."""
    circulation_names = (
        "circulation_positive",
        "circulation_negative",
        "circulation_net",
    )
    for name in circulation_names:
        assert name in vz.TIME_SERIES_FIELDS
        assert vz.TIME_SERIES_FIELDS.count(name) == 1


def test_plot_time_series_has_signed_circulation_panel():
    """The diagnostic figure must expose positive, negative and net curves."""
    time = np.arange(4, dtype=float)
    fields = _manufactured_time_series_fields(time)
    figure = vz.plot_time_series(time, fields)

    try:
        assert len(figure.axes) == 5
        circulation_axis = figure.axes[3]
        assert circulation_axis.get_ylabel() == "circulation"

        labelled_lines = {
            line.get_label(): np.asarray(line.get_ydata(), dtype=float)
            for line in circulation_axis.get_lines()
            if not line.get_label().startswith("_")
        }

        assert r"$\Gamma_+$" in labelled_lines
        assert r"$\Gamma_-$" in labelled_lines
        assert r"$\Gamma_{\mathrm{net}}$" in labelled_lines
        assert np.allclose(
            labelled_lines[r"$\Gamma_+$"], fields["circulation_positive"]
        )
        assert np.allclose(
            labelled_lines[r"$\Gamma_-$"], fields["circulation_negative"]
        )
        assert np.allclose(
            labelled_lines[r"$\Gamma_{\mathrm{net}}$"],
            fields["circulation_net"],
        )
        assert np.all(fields["circulation_positive"] >= 0.0)
        assert np.all(fields["circulation_negative"] <= 0.0)
        assert np.allclose(
            fields["circulation_net"],
            fields["circulation_positive"] + fields["circulation_negative"],
        )

        # A zero reference line belongs to the circulation panel only as
        # a visual aid; it must not replace any of the three saved curves.
        zero_lines = [
            np.asarray(line.get_ydata(), dtype=float)
            for line in circulation_axis.get_lines()
            if line.get_label().startswith("_")
        ]
        assert any(np.allclose(line, 0.0) for line in zero_lines)
    finally:
        import matplotlib.pyplot as plt
        plt.close(figure)
