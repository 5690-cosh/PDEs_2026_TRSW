# TRSW experiment runner and visualisation guide

This repository runs the frozen bounded thermal rotating shallow-water (TRSW)
experiment matrix and writes each experiment to a case-specific NetCDF file.
The production configuration uses a bounded Arakawa C-grid, classical RK4,
4000 physical integration steps, and 401 retained output states.

## 1. Install the environment

Use a Python environment in the repository directory and install the pinned
packages:

    pip install -r requirements.txt

The pinned reference environment contains NumPy, netCDF4, Matplotlib, and
pytest. Before starting a production experiment, run the regression suite:

    pytest -q

The current known-good package result is:

    62 passed

Matplotlib/Pyparsing deprecation warnings may be printed by the installed
libraries; they are not TRSW test failures.

## 2. Select one experiment

Open `parameters.py` and change only the authoritative experiment selector:

    case_id = "S0_B0"

Valid cases are:

| Case | Surface state | Buoyancy state | Role |
| --- | --- | --- | --- |
| `S0_B0` | flat, A_xi = 0 | uniform warm | null control |
| `S0_B1` | flat, A_xi = 0 | weak-gradient cold filament | buoyancy-only control |
| `S0_B2` | flat, A_xi = 0 | strong-gradient cold filament | buoyancy-only control |
| `S1_B0` | Gaussian, A_xi = 0.005 | uniform warm | thickness-only control |
| `S1_B1` | Gaussian, A_xi = 0.005 | weak-gradient cold filament | interacting |
| `S1_B2` | Gaussian, A_xi = 0.005 | strong-gradient cold filament | interacting |
| `S2_B0` | Gaussian, A_xi = 0.010 | uniform warm | thickness-only control |
| `S2_B1` | Gaussian, A_xi = 0.010 | weak-gradient cold filament | interacting |
| `S2_B2` | Gaussian, A_xi = 0.010 | strong-gradient cold filament | interacting |

Do not manually edit `surface_mode`, `buoyancy_mode`, `xi_amplitude`, or
`filament_delta_n` to switch scientific cases. They are derived from
`case_id`.

## 3. Run the experiment

From the directory containing the TRSW Python files:

    python main.py

`main.py` performs initialization, advances the rolling prognostic state with
classical four-stage RK4, copies selected completed steps into retained
history, runs runtime diagnostics, and saves the finished data set.

The frozen baseline run contract is:

| Setting | Value |
| --- | ---: |
| scalar grid | 128 x 128 |
| dt | 0.0025 |
| final time | 10 |
| RK4 advances | 4000 |
| save interval | every 10 steps |
| saved-state interval | 0.025 |
| retained states | 401 including t = 0 |

The cleaned console output distinguishes the retained `record` from the
physical `integration_step`. The final retained state is therefore record 400
at integration step 4000 and t = 10.

### Output location

For the standard numerical configuration the output pattern is:

    experiments/<CASE>/nx128_dt0p0025_save010/trsw_<CASE>.nc

For example, `S0_B1` is written to:

    experiments/S0_B1/nx128_dt0p0025_save010/trsw_S0_B1.nc

The saver creates missing parent directories automatically. By default,
`overwrite = False`, so an existing result is not silently replaced. If you
intend to rerun a case into the same path, either preserve/rename the existing
file or deliberately change the overwrite setting in `parameters.py`.

## 4. Visualise an experiment

All visualisation commands use the NetCDF output explicitly:

    python visualise.py --input PATH_TO_FILE.nc --mode MODE

To see every current command-line option:

    python visualise.py --help

### Recommended first plot: complete diagnostic time series

    python visualise.py --input experiments/S0_B1/nx128_dt0p0025_save010/trsw_S0_B1.nc --mode timeseries

The time-series figure contains five diagnostic panels, including the frozen
signed circulation measures:

- Gamma+ : domain-integrated positive relative circulation;
- Gamma- : domain-integrated negative relative circulation;
- Gamma_net = Gamma+ + Gamma-.

Save the diagnostics without opening an interactive window:

    python visualise.py --input experiments/S0_B1/nx128_dt0p0025_save010/trsw_S0_B1.nc --mode timeseries --save S0_B1_diagnostics.png --no-show

## 5. Core science visualisations

### Thickness and buoyancy gradients

Total-thickness gradient magnitude:

    python visualise.py --input PATH_TO_FILE.nc --mode scalar --field grad_D_magnitude

Thermal/buoyancy gradient magnitude:

    python visualise.py --input PATH_TO_FILE.nc --mode scalar --field grad_theta_magnitude

Gradient misalignment angle:

    python visualise.py --input PATH_TO_FILE.nc --mode scalar --field misalignment_angle

### Thickness-buoyancy interaction

Dedicated signed-Jacobian mode:

    python visualise.py --input PATH_TO_FILE.nc --mode jacobian

Or plot the raw signed Jacobian as a scalar field:

    python visualise.py --input PATH_TO_FILE.nc --mode scalar --field signed_jacobian

### Vorticity and circulation structure

Relative vorticity:

    python visualise.py --input PATH_TO_FILE.nc --mode scalar --field relative_vorticity

Velocity arrows with a background field:

    python visualise.py --input PATH_TO_FILE.nc --mode quiver --field relative_vorticity

Reduce the spatial arrow density when needed:

    python visualise.py --input PATH_TO_FILE.nc --mode quiver --field relative_vorticity --arrow-stride 4

Velocity magnitude:

    python visualise.py --input PATH_TO_FILE.nc --mode speed

### PV diagnostics

PV-source field:

    python visualise.py --input PATH_TO_FILE.nc --mode scalar --field pv_source

Combined PV budget:

    python visualise.py --input PATH_TO_FILE.nc --mode pvbudget

Combined forcing/interaction diagnostics:

    python visualise.py --input PATH_TO_FILE.nc --mode forcing

### Energy

    python visualise.py --input PATH_TO_FILE.nc --mode energy

## 6. Scalar fields available for animation

`--mode scalar --field FIELD` accepts:

- `xi`
- `gamma`
- `D`
- `theta`
- `theta_rho`
- `rho`
- `D_x`, `D_y`
- `grad_D_magnitude`
- `theta_x`, `theta_y`
- `grad_theta_magnitude`
- `misalignment_angle`
- `signed_jacobian`
- `relative_vorticity`
- `total_vorticity`
- `potential_vorticity`
- `pv_source`
- `material_pv_tendency`
- `pv_budget_residual`

For example:

    python visualise.py --input PATH_TO_FILE.nc --mode scalar --field theta_rho

## 7. 3-D surface plots

The current 3-D surface mode supports `xi`, `D`, and `theta`.

Free surface:

    python visualise.py --input PATH_TO_FILE.nc --mode surface --field xi

Total thickness:

    python visualise.py --input PATH_TO_FILE.nc --mode surface --field D

Thermal field:

    python visualise.py --input PATH_TO_FILE.nc --mode surface --field theta

## 8. Save animations

Animated modes can be written as GIF or MP4. GIF output uses Matplotlib's
Pillow writer; MP4 requires FFmpeg to be available on the system.

Example GIF:

    python visualise.py --input PATH_TO_FILE.nc --mode scalar --field relative_vorticity --save relative_vorticity.gif --no-show

Use a larger saved-record stride to reduce the number of animation frames:

    python visualise.py --input PATH_TO_FILE.nc --mode scalar --field relative_vorticity --stride 4 --save relative_vorticity.gif --no-show

Change playback timing with `--interval` (milliseconds per frame), for example:

    python visualise.py --input PATH_TO_FILE.nc --mode jacobian --stride 2 --interval 60 --save jacobian.gif --no-show

For MP4, use an `.mp4` output filename instead of `.gif` after installing
FFmpeg.

## 9. Suggested workflow for each case

1. Set `case_id` in `parameters.py`.
2. Run `python main.py`.
3. Confirm the run reaches `integration_step=4000`, `record=400`, and `t=10`.
4. Run the complete diagnostic time-series plot.
5. Inspect the signed Jacobian and relative vorticity.
6. Inspect `grad_D_magnitude`, `grad_theta_magnitude`, and
   `misalignment_angle` for the gradient-interaction question.
7. Inspect `pv_source`/`pvbudget` and the circulation time series.
8. Save any figures or animations needed for cross-case comparison.
9. Change only `case_id` and repeat for the next experiment.

A compact example for `S1_B2` is:

    # In parameters.py: case_id = "S1_B2"
    python main.py
    python visualise.py --input experiments/S1_B2/nx128_dt0p0025_save010/trsw_S1_B2.nc --mode timeseries
    python visualise.py --input experiments/S1_B2/nx128_dt0p0025_save010/trsw_S1_B2.nc --mode jacobian
    python visualise.py --input experiments/S1_B2/nx128_dt0p0025_save010/trsw_S1_B2.nc --mode scalar --field relative_vorticity
    python visualise.py --input experiments/S1_B2/nx128_dt0p0025_save010/trsw_S1_B2.nc --mode quiver --field relative_vorticity

## 10. Important safeguards

- Do not silently add diffusion, viscosity, relaxation, cooling, forcing,
  clipping, filtering, MUSCL, or Van Leer reconstruction to the frozen model.
- The physical wall-normal velocities are constrained exactly to zero.
- The connected thermal trace is a geometric stencil trace; scalar-centre
  boundary rows and columns are not overwritten with it.
- Keep the standard run at 4000 physical RK4 steps and 401 retained states
  unless intentionally performing a separate numerical-convergence study.
- A small net circulation does not imply weak circulation: inspect Gamma+ and
  Gamma- separately because large opposite-signed contributions can cancel in
  Gamma_net.
- Preserve existing NetCDF outputs when comparing cases; overwrite protection
  is enabled specifically to prevent accidental replacement.

## 11. Troubleshooting

### Output file already exists

If the saver raises `FileExistsError`, the requested NetCDF file already
exists and `overwrite=False`. Preserve the existing result or deliberately
change the overwrite policy before rerunning.

### Visualiser cannot find the file

Pass the case-specific NetCDF path explicitly with `--input`. The visualiser's
legacy default filename is not the standard case-specific `experiments/...`
path produced by the current experiment runner.

### MP4 saving fails

Install FFmpeg and ensure the `ffmpeg` executable is available on `PATH`, or
save the animation as GIF instead.

### Run the regression suite

If a code change causes unexpected behaviour, first run:

    pytest -q

The current validated reference package passes 62 tests. Changes to governing
physics should not be introduced merely to make a failing test pass.
