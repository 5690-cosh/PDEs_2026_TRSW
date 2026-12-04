"""Generate the standard TRSW visual set for one or more experiment cases.

For every selected case this script creates:

1. ``<case>_theta_D.<gif|mp4>``
   Two-panel animation of scalar model buoyancy ``theta`` and total depth ``D``.
2. ``<case>_forcing.<gif|mp4>``
   The diagnostics produced by ``visualise.py --mode forcing``.
3. ``<case>_grad_theta_D.<gif|mp4>``
   Two-panel animation of ``|grad theta|`` and ``|grad D|``.
4. ``<case>_pv_circulation.png``
   Static diagnostic figure containing PV-source/PV-tendency RMS time series
   and positive, negative, and net circulation time series.

The default input layout is the TRSW experiment tree::

    experiments/<case>/nx128_dt0p0025_save010/trsw_<case>.nc

Use ``--input-dir`` or ``--input-pattern`` only when a different layout is
needed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import visualise


ALL_CASES = (
    "S0_B0", "S0_B1", "S0_B2",
    "S1_B0", "S1_B1", "S1_B2",
    "S2_B0", "S2_B1", "S2_B2",
)

STATE_FIELDS = ("theta", "D")
GRADIENT_FIELDS = ("grad_theta_magnitude", "grad_D_magnitude")
DIAGNOSTIC_FIELDS = (
    "pv_source_rms",
    "material_pv_tendency_rms",
    "circulation_positive",
    "circulation_negative",
    "circulation_net",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate the standard visual set for TRSW experiment cases."
    )
    parser.add_argument(
        "--input-dir", type=Path, default=Path("experiments"),
        help="Experiment root directory (default: experiments).",
    )
    parser.add_argument(
        "--input-pattern",
        default="{case}/nx128_dt0p0025_save010/trsw_{case}.nc",
        help=("Filename/path pattern relative to --input-dir. It must contain "
              "'{case}' (default: "
              "{case}/nx128_dt0p0025_save010/trsw_{case}.nc)."),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("visuals"),
        help="Directory for generated visuals (default: visuals).",
    )
    parser.add_argument(
        "--visualise-script", type=Path,
        default=Path(__file__).with_name("visualise.py"),
        help="Path to visualise.py (default: beside this script).",
    )
    parser.add_argument(
        "--cases", nargs="+", choices=ALL_CASES, default=list(ALL_CASES),
        help="Cases to process (default: all nine cases).",
    )
    parser.add_argument(
        "--animation-format", choices=("gif", "mp4"), default="gif",
        help="Animation output format (default: gif).",
    )
    parser.add_argument(
        "--no-animations", action="store_true",
        help=("Do not generate theta/D, gradient, or forcing animations; "
              "generate only static PNG outputs."),
    )
    parser.add_argument("--stride", type=int, default=4,
                        help="Saved-record stride for animations (default: 4).")
    parser.add_argument("--interval", type=int, default=80,
                        help="Animation frame interval in ms (default: 80).")
    parser.add_argument("--dpi", type=int, default=150,
                        help="Output resolution (default: 150 dpi).")
    parser.add_argument(
        "--static-time-index", type=int, default=-1,
        help=("Saved-time index for static spatial figures; -1 selects the "
              "final saved state (default: -1)."),
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Do not regenerate outputs that already exist.",
    )
    return parser.parse_args(argv)


def validate_args(args):
    if "{case}" not in args.input_pattern:
        raise ValueError("--input-pattern must contain the literal placeholder '{case}'.")
    if args.stride < 1:
        raise ValueError("--stride must be at least 1.")
    if args.interval < 1:
        raise ValueError("--interval must be at least 1 ms.")
    if not args.visualise_script.is_file():
        raise FileNotFoundError(args.visualise_script)


def make_theta_depth_animation(input_file, output_file, stride, interval, dpi):
    x, y, time, fields = visualise.load_fields(input_file, STATE_FIELDS)
    figure, animation_object = visualise.animate_panels(
        x, y, time, fields, STATE_FIELDS, stride=stride, interval=interval
    )
    figure.suptitle(f"theta and total depth D: {input_file.stem}")
    visualise.save_animation(animation_object, output_file, interval, dpi=dpi)
    plt.close(figure)



def make_gradient_animation(input_file, output_file, stride, interval, dpi):
    """Create one two-panel animation of |grad theta| and |grad D|."""
    x, y, time, fields = visualise.load_fields(input_file, GRADIENT_FIELDS)
    figure, animation_object = visualise.animate_panels(
        x, y, time, fields, GRADIENT_FIELDS, stride=stride, interval=interval
    )
    figure.suptitle(f"gradient magnitudes: {input_file.stem}")
    visualise.save_animation(animation_object, output_file, interval, dpi=dpi)
    plt.close(figure)

def run_forcing_mode(args, input_file, output_file):
    command = [
        sys.executable,
        str(args.visualise_script),
        "--input", str(input_file),
        "--mode", "forcing",
        "--stride", str(args.stride),
        "--interval", str(args.interval),
        "--save", str(output_file),
        "--dpi", str(args.dpi),
        "--no-show",
    ]
    subprocess.run(command, check=True)



def _static_index(time, requested_index):
    """Resolve a possibly-negative saved-time index."""
    ntime = len(time)
    index = requested_index if requested_index >= 0 else ntime + requested_index
    if not 0 <= index < ntime:
        raise IndexError(
            f"static time index {requested_index} is outside {ntime} saved states"
        )
    return index


def _plot_static_field(axis, x, y, field, name, time_value):
    """Plot one scalar-centred field using visualise.py colour conventions."""
    data = visualise._finite_array(field)
    norm, cmap = visualise._field_norm_and_cmap(name, data)
    extent = visualise._scalar_extent(x, y)
    image = axis.imshow(
        data, origin="lower", extent=extent, aspect="equal", cmap=cmap, norm=norm
    )
    axis.set_title(f"{name}, t={time_value:.3f}")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    return image


def make_static_spatial_figure(input_file, output_file, dpi, time_index=-1):
    """Save static panels corresponding to the three spatial GIF products."""
    names = STATE_FIELDS + GRADIENT_FIELDS + visualise.FORCING_FIELDS
    x, y, time, fields = visualise.load_fields(input_file, names)
    index = _static_index(time, time_index)

    figure, axes = plt.subplots(2, 4, figsize=(20, 9), constrained_layout=True)
    axes = axes.ravel()
    for axis, name in zip(axes, names):
        image = _plot_static_field(
            axis, x, y, fields[name][index], name, float(time[index])
        )
        figure.colorbar(image, ax=axis, shrink=0.85)
    figure.suptitle(
        f"Static spatial diagnostics: {input_file.stem}, t={float(time[index]):.3f}"
    )
    figure.savefig(output_file, dpi=dpi)
    plt.close(figure)

def make_pv_circulation_figure(input_file, output_file, dpi):
    _, _, time, fields = visualise.load_fields(input_file, DIAGNOSTIC_FIELDS)

    figure, axes = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, constrained_layout=True
    )

    axes[0].plot(
        time, fields["pv_source_rms"], label="PV source RMS", linewidth=1.8
    )
    axes[0].plot(
        time, fields["material_pv_tendency_rms"],
        label="material PV tendency RMS", linewidth=1.8
    )
    axes[0].set_ylabel("PV diagnostic")
    axes[0].set_title("PV source and material PV tendency")

    axes[1].plot(
        time, fields["circulation_positive"], label=r"$\Gamma_+$"
    )
    axes[1].plot(
        time, fields["circulation_negative"], label=r"$\Gamma_-$"
    )
    axes[1].plot(
        time, fields["circulation_net"], label=r"$\Gamma_{\mathrm{net}}$",
        linewidth=1.8,
    )
    axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    axes[1].set_ylabel("circulation")
    axes[1].set_xlabel("time")
    axes[1].set_title("Positive, negative, and net circulation")

    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()

    figure.suptitle(f"PV and circulation diagnostics: {input_file.stem}")
    figure.savefig(output_file, dpi=dpi)
    plt.close(figure)


def main(argv=None):
    args = parse_args(argv)
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    for case in args.cases:
        input_file = args.input_dir / args.input_pattern.format(case=case)
        if not input_file.is_file():
            failures.append(f"{case}: missing input {input_file}")
            print(f"SKIP {case}: input not found: {input_file}", file=sys.stderr)
            continue

        state_output = args.output_dir / (
            f"{case}_theta_D.{args.animation_format}"
        )
        forcing_output = args.output_dir / (
            f"{case}_forcing.{args.animation_format}"
        )
        gradient_output = args.output_dir / (
            f"{case}_grad_theta_D.{args.animation_format}"
        )
        static_output = args.output_dir / f"{case}_static.png"
        diagnostic_output = args.output_dir / f"{case}_pv_circulation.png"

        try:
            if not args.no_animations:
                if not (args.skip_existing and state_output.exists()):
                    make_theta_depth_animation(
                        input_file, state_output, args.stride, args.interval, args.dpi
                    )
                if not (args.skip_existing and forcing_output.exists()):
                    run_forcing_mode(args, input_file, forcing_output)
                if not (args.skip_existing and gradient_output.exists()):
                    make_gradient_animation(
                        input_file, gradient_output, args.stride, args.interval, args.dpi
                    )
            if not (args.skip_existing and static_output.exists()):
                make_static_spatial_figure(
                    input_file, static_output, args.dpi, args.static_time_index
                )
            if not (args.skip_existing and diagnostic_output.exists()):
                make_pv_circulation_figure(
                    input_file, diagnostic_output, args.dpi
                )
            outputs = [static_output, diagnostic_output]
            if not args.no_animations:
                outputs = [state_output, gradient_output, forcing_output] + outputs
            print(f"PASS {case}: " + ", ".join(str(path) for path in outputs))
        except Exception as exc:
            failures.append(f"{case}: {exc}")
            print(f"FAIL {case}: {exc}", file=sys.stderr)

    if failures:
        details = "\n".join(f"  - {item}" for item in failures)
        raise SystemExit(f"One or more case visualisations failed:\n{details}")


if __name__ == "__main__":
    main()
