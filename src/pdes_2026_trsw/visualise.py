"""Visualise TRSW NetCDF output.

Modes: surface, scalar, speed, forcing, pvbudget and timeseries.  Field limits
are fixed over all frames.  Signed fields use zero-centred normalization.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import (
    Normalize,
    TwoSlopeNorm,
)

import numpy as np
from netCDF4 import Dataset


DEFAULT_FILE = (
    "trsw_cgrid_periodic.nc"
)


SIGNED = {
    "signed_jacobian",
    "relative_vorticity",
    "pv_source",
    "material_pv_tendency",
    "pv_budget_residual",
}
SCALAR_FIELDS = (
    "xi",
    "gamma",
    "D",
    "theta",
    "theta_rho",
    "rho",
    "misalignment_angle",
    "signed_jacobian",
    "relative_vorticity",
    "total_vorticity",
    "potential_vorticity",
    "pv_source",
    "material_pv_tendency",
    "pv_budget_residual",
)


FORCING_FIELDS = (
    "misalignment_angle",
    "signed_jacobian",
    "relative_vorticity",
    "potential_vorticity",
)


PVBUDGET_FIELDS = (
    "pv_source",
    "material_pv_tendency",
    "pv_budget_residual",
)

SERIES_FIELDS = (
    "signed_jacobian_rms",
    "vorticity_rms",
    "vorticity_max_abs",
    "enstrophy",
    "pv_source_rms",
    "material_pv_tendency_rms",
    "pv_budget_residual_rms",
)


def _read(
    nc,
    name,
):
    if name not in nc.variables:
        raise KeyError(
            f"{name!r} not found in NetCDF file"
        )

    return np.ma.filled(
        nc.variables[name][:],
        np.nan,
    ).astype(float)


def load(
    filename,
    names,
):
    with Dataset(
        filename
    ) as nc:

        x = _read(
            nc,
            "x",
        )

        y = _read(
            nc,
            "y",
        )

        t = _read(
            nc,
            "time",
        )

        values = {
            name: _read(
                nc,
                name,
            )
            for name
            in names
        }

    return (
        x,
        y,
        t,
        values,
    )
def velocity_at_cell_centres(
    u,
    v,
):
    """Previous-face interpolation for NetCDF arrays in (time,y,x) order."""
    return (
        0.5
        * (
            u
            + np.roll(
                u,
                shift=1,
                axis=2,
            )
        ),

        0.5
        * (
            v
            + np.roll(
                v,
                shift=1,
                axis=1,
            )
        ),
    )


def finite_limits(a):
    f = np.asarray(a)[
        np.isfinite(a)
    ]

    if f.size == 0:
        raise ValueError(
            "field has no finite values"
        )

    lo = float(
        f.min()
    )

    hi = float(
        f.max()
    )
    if np.isclose(
        lo,
        hi,
    ):
        pad = max(
            abs(lo) * 1e-6,
            1e-12,
        )

        lo -= pad
        hi += pad

    return lo, hi


def norm_for(
    name,
    a,
    shared_amplitude=None,
):
    if (
        name
        == "misalignment_angle"
    ):
        return (
            Normalize(
                0.0,
                np.pi,
            ),
            "viridis",
        )

    lo, hi = finite_limits(
        a
    )

    if (
        name in SIGNED
        or lo < 0.0 < hi
    ):
        amp = (
            float(
                shared_amplitude
            )
            if shared_amplitude
            is not None
            else max(
                abs(lo),
                abs(hi),
            )
        )

        amp = max(
            amp,
            1e-12,
        )

        return (
            TwoSlopeNorm(
                vmin=-amp,
                vcenter=0.0,
                vmax=amp,
            ),
            "RdBu_r",
        )

    return (
        Normalize(
            lo,
            hi,
        ),
        "viridis",
    )
def frame_indices(
    nt,
    stride,
):
    if stride < 1:
        raise ValueError(
            "--stride must be at least 1"
        )

    idx = np.arange(
        0,
        nt,
        stride,
        dtype=int,
    )

    return (
        np.append(
            idx,
            nt - 1,
        )
        if idx[-1]
        != nt - 1
        else idx
    )
def animate_panels(
    x,
    y,
    t,
    arrays,
    names,
    stride,
    interval,
):
    frames = frame_indices(
        len(t),
        stride,
    )

    n = len(
        names
    )

    ncols = (
        2
        if n == 4
        else n
    )

    nrows = int(
        np.ceil(
            n / ncols
        )
    )

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(
            5.2 * ncols,
            4.3 * nrows,
        ),
        squeeze=False,
        constrained_layout=True,
    )

    axes = axes.ravel()
    images = []

    shared = None

    if tuple(
        names[:2]
    ) == (
        "pv_source",
        "material_pv_tendency",
    ):
        shared = max(
            np.nanmax(
                np.abs(
                    arrays[
                        names[0]
                    ]
                )
            ),
            np.nanmax(
                np.abs(
                    arrays[
                        names[1]
                    ]
                )
            ),
        )

    for (
        k,
        name,
    ) in enumerate(
        names
    ):
        amp = (
            shared
            if (
                k < 2
                and shared
                is not None
            )
            else None
        )

        norm, cmap = norm_for(
            name,
            arrays[name],
            amp,
        )

        im = axes[k].imshow(
            arrays[name][
                frames[0]
            ],
            origin="lower",
            extent=(
                x[0],
                x[-1],
                y[0],
                y[-1],
            ),
            aspect="auto",
            cmap=cmap,
            norm=norm,
        )

        axes[k].set_title(
            name
        )

        axes[k].set_xlabel(
            "x"
        )

        axes[k].set_ylabel(
            "y"
        )

        cb = fig.colorbar(
            im,
            ax=axes[k],
            pad=0.02,
        )

        if (
            name
            == "misalignment_angle"
        ):
            cb.set_ticks(
                [
                    0,
                    np.pi / 2,
                    np.pi,
                ]
            )

            cb.set_ticklabels(
                [
                    "0",
                    "pi/2",
                    "pi",
                ]
            )

        images.append(
            im
        )

    for ax in axes[n:]:
        ax.set_visible(
            False
        )

    title = fig.suptitle(
        f"t = {t[frames[0]]:.6g}"
    )

    def update(k):
        frame = int(
            frames[k]
        )

        for (
            im,
            name,
        ) in zip(
            images,
            names,
        ):
            im.set_data(
                arrays[name][frame]
            )

        title.set_text(
            f"t = {t[frame]:.6g}"
        )

        return (
            tuple(images)
            + (title,)
        )

    return (
        fig,
        animation.FuncAnimation(
            fig,
            update,
            frames=len(frames),
            interval=interval,
            blit=False,
        ),
    )
def surface_animation(
    x,
    y,
    t,
    a,
    name,
    stride,
    interval,
):
    frames = frame_indices(
        len(t),
        stride,
    )

    lo, hi = finite_limits(
        a
    )

    X, Y = np.meshgrid(
        x,
        y,
        indexing="xy",
    )

    fig = plt.figure(
        figsize=(
            10,
            7,
        )
    )

    ax = fig.add_subplot(
        111,
        projection="3d",
    )

    def draw(k):
        frame = int(
            frames[k]
        )

        ax.clear()

        surf = ax.plot_surface(
            X,
            Y,
            a[frame],
            cmap="viridis",
            vmin=lo,
            vmax=hi,
            linewidth=0,
        )

        ax.set(
            xlabel="x",
            ylabel="y",
            zlabel=name,
            zlim=(
                lo,
                hi,
            ),
        )

        ax.set_title(
            f"{name}; "
            f"t={t[frame]:.6g}"
        )

        return (
            surf,
        )

    return (
        fig,
        animation.FuncAnimation(
            fig,
            draw,
            frames=len(frames),
            interval=interval,
            blit=False,
        ),
    )

def timeseries_figure(
    t,
    values,
):
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(
            10,
            10,
        ),
        sharex=True,
        constrained_layout=True,
    )

    axes[0].plot(
        t,
        values[
            "signed_jacobian_rms"
        ],
        label="J rms",
    )

    axes[0].plot(
        t,
        values[
            "pv_source_rms"
        ],
        label="PV source rms",
    )


    axes[0].plot(
        t,
        values[
            "material_pv_tendency_rms"
        ],
        label="material PV tendency rms",
    )

    axes[0].plot(
        t,
        values[
            "pv_budget_residual_rms"
        ],
        label="PV residual rms",
    )

    axes[1].plot(
        t,
        values[
            "vorticity_rms"
        ],
        label="vorticity rms",
    )

    axes[1].plot(
        t,
        values[
            "vorticity_max_abs"
        ],
        label="max abs vorticity",
    )

    axes[2].plot(
        t,
        values[
            "enstrophy"
        ],
        label="enstrophy",
    )

    for ax in axes:
        ax.grid(
            True,
            alpha=0.3,
        )

        ax.legend()

    axes[-1].set_xlabel(
        "time"
    )

    return fig


def save_animation(
    anim,
    output,
    interval,
    dpi,
):
    suffix = Path(
        output
    ).suffix.lower()

    fps = max(
        1,
        round(
            1000
            / interval
        ),
    )

    if suffix == ".gif":
        writer = (
            animation.PillowWriter(
                fps=fps
            )
        )

    elif suffix == ".mp4":
        if not animation.writers.is_available(
            "ffmpeg"
        ):
            raise RuntimeError(
                "FFmpeg is unavailable; use GIF or install FFmpeg"
            )

        writer = (
            animation.FFMpegWriter(
                fps=fps,
                bitrate=2400,
            )
        )

    else:
        raise ValueError(
            "animations must be saved as .gif or .mp4"
        )

    anim.save(
        output,
        writer=writer,
        dpi=dpi,
    )
def parse_args():
    ap = argparse.ArgumentParser(
        description=(
            "Visualise TRSW NetCDF output"
        )
    )

    ap.add_argument(
        "--input",
        default=DEFAULT_FILE,
    )

    ap.add_argument(
        "--mode",
        choices=(
            "surface",
            "scalar",
            "speed",
            "forcing",
            "pvbudget",
            "timeseries",
        ),
        default="surface",
    )

    ap.add_argument(
        "--field",
        choices=SCALAR_FIELDS,
        default="xi",
    )

    ap.add_argument(
        "--stride",
        type=int,
        default=1,
    )

    ap.add_argument(
        "--interval",
        type=int,
        default=40,
    )

    ap.add_argument(
        "--save",
    )

    ap.add_argument(
        "--no-show",
        action="store_true",
    )

    ap.add_argument(
        "--dpi",
        type=int,
        default=150,
    )

    return ap.parse_args()

def main():
    args = parse_args()

    if not Path(
        args.input
    ).is_file():
        raise FileNotFoundError(
            args.input
        )

    if (
        args.mode
        == "timeseries"
    ):
        _, _, t, values = load(
            args.input,
            SERIES_FIELDS,
        )

        fig = timeseries_figure(
            t,
            values,
        )

        if args.save:
            fig.savefig(
                args.save,
                dpi=args.dpi,
            )

        if not args.no_show:
            plt.show()
        else:
            plt.close(
                fig
            )

        return

    if (
        args.mode
        == "speed"
    ):
        x, y, t, values = load(
            args.input,
            (
                "u",
                "v",
            ),
        )

        uc, vc = (
            velocity_at_cell_centres(
                values["u"],
                values["v"],
            )
        )


        arrays = {
            "speed":
                np.hypot(
                    uc,
                    vc,
                )
        }

        names = (
            "speed",
        )

    elif (
        args.mode
        == "forcing"
    ):
        x, y, t, arrays = load(
            args.input,
            FORCING_FIELDS,
        )

        names = (
            FORCING_FIELDS
        )

    elif (
        args.mode
        == "pvbudget"
    ):
        x, y, t, arrays = load(
            args.input,
            PVBUDGET_FIELDS,
        )

        names = (
            PVBUDGET_FIELDS
        )

    else:
        x, y, t, arrays = load(
            args.input,
            (
                args.field,
            ),
        )

        names = (
            args.field,
        )

    if (
        args.mode
        == "surface"
    ):
        fig, anim = (
            surface_animation(
                x,
                y,
                t,
                arrays[
                    args.field
                ],
                args.field,
                args.stride,
                args.interval,
            )
        )

    else:
        fig, anim = (
            animate_panels(
                x,
                y,
                t,
                arrays,
                names,
                args.stride,
                args.interval,
            )
        )

    if args.save:
        save_animation(
            anim,
            args.save,
            args.interval,
            args.dpi,
        )

    if not args.no_show:
        plt.show()
    else:
        plt.close(
            fig
        )


if __name__ == "__main__":
    main()

