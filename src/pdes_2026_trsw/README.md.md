# Shallow-Water Equation Solver

A Python/NumPy translation of a Fortran 95 shallow-water equation model. This version is intentionally a **fidelity-first translation**: it preserves the original program structure, array shapes, timestep convention, numerical expressions, periodic boundaries, and NetCDF output behaviour as closely as practical.

## Model overview

The model evolves three two-dimensional fields over time:

- `u`: velocity in the x direction, in m/s
- `v`: velocity in the y direction, in m/s
- `h`: fluid height, in m

The tendency calculation includes:

- nonlinear advection
- Coriolis acceleration
- gravitational or pressure-gradient acceleration
- linear viscous drag
- horizontal diffusion
- periodic boundaries in both spatial directions

Time integration uses the classical four-stage, fourth-order Runge-Kutta method (RK4).

## Project files

| File | Purpose |
| --- | --- |
| `main.py` | Program entry point. Initializes the model, advances all timesteps, and saves the output. |
| `parameters.py` | Defines model constants and allocates the shared NumPy arrays. It represents both the original Fortran `params` and `model_vars` modules. |
| `initializer.py` | Creates the coordinate arrays, mesh grids, Coriolis field, and initial conditions. |
| `swe_rk4.py` | Implements RK4 integration, shallow-water tendencies, and periodic neighbour indexing. |
| `saver.py` | Writes the coordinates and model fields to a NetCDF file. |

## Requirements

- Python 3.9 or later
- NumPy
- netCDF4

Install the Python dependencies with:

```bash
python -m pip install numpy netCDF4
```

## Running the model

Place all five Python files in the same directory, then run:

```bash
python main.py
```

The execution sequence is:

1. `main.py` imports the shared state from `parameters.py`.
2. `initializer.init()` initializes the coordinates and model fields.
3. `swe_rk4.rk4()` advances the solution for `nt - 1` timesteps.
4. `saver.data_saver()` writes the complete simulation to NetCDF.

By default, the output file is:

```text
datas_large_rotation.nc
```

The saver uses no-clobber behaviour. If the output file already exists, the run will fail rather than overwrite it. Rename or remove the existing file before rerunning, or change `fname` in `parameters.py`.

## Default configuration

| Parameter | Value | Meaning |
| --- | ---: | --- |
| `nx` | 101 | Number of x grid points |
| `ny` | 101 | Number of y grid points |
| `nt` | 10001 | Number of stored time levels |
| `xstart`, `xend` | -5.0, 5.0 | x-domain limits |
| `ystart`, `yend` | -6.0, 6.0 | y-domain limits |
| `tstart`, `tend` | 0.0, 1000.0 | Simulation time limits |
| `dx` | 0.1 | x-grid spacing |
| `dy` | 0.12 | y-grid spacing |
| `dt` | 0.1 | Time step |
| `g` | 9.8065 | Gravitational acceleration |
| `H0` | 1.0 | Base fluid height |
| `omega` | 0.1 | Rotation parameter |
| `vd` | 0.001 | Linear drag coefficient |
| `nu` | 1.5e-5 | Fluid viscosity |
| `perturb` | 0.01 | Initial height-perturbation amplitude |

All model-state and coordinate arrays use NumPy `float64` values. Multidimensional arrays are allocated with Fortran-style memory ordering where applicable.

## Initial conditions

The coordinate arrays are generated from the configured domain limits and grid spacings. The velocity fields start at rest:

```text
u(x, y, 0) = 0
v(x, y, 0) = 0
```

The initial height is a Gaussian depression centred at the origin:

```text
h(x, y, 0) = H0 - perturb * exp(-(x^2 + y^2))
```

The Coriolis field varies with y:

```text
f(y) = 2 * omega * sin(pi * y / Ly)
```

`meshgrid2d()` retains the literal behaviour of the supplied Fortran `SPREAD` expressions. With the default square grid, this produces arrays satisfying:

```text
xx(i, j) = x(j)
yy(i, j) = y(i)
```

## Numerical method

For a state vector `q`, one RK4 step is:

```text
k1 = F(q_n)
k2 = F(q_n + dt*k1/2)
k3 = F(q_n + dt*k2/2)
k4 = F(q_n + dt*k3)

q_(n+1) = q_n + dt*(k1 + 2*k2 + 2*k3 + k4)/6
```

The Python implementation preserves the Fortran convention that the logical timestep argument passed to `rk4()` is 1-based. Consequently, Fortran time level `ts` is stored at NumPy index `ts - 1`, and the new Fortran level `ts + 1` is stored at NumPy index `ts`.

The `indices()` function implements periodic boundaries. At either edge, the neighbouring index wraps to the opposite side of the domain.

## NetCDF output

The output contains these dimensions:

- `X Distance`
- `Y Distance`
- `T Time`

It contains these variables:

| NetCDF variable | Units | On-disk dimensions |
| --- | --- | --- |
| `X Distance` | `meters_east` | `(X Distance)` |
| `Y Distance` | `meters_north` | `(Y Distance)` |
| `T Time` | `seconds_forward` | `(T Time)` |
| `U_Velocity` | `m/s` | `(T Time, Y Distance, X Distance)` |
| `V_Velocity` | `m/s` | `(T Time, Y Distance, X Distance)` |
| `H_Level` | `m` | `(T Time, Y Distance, X Distance)` |
| `F_Coriolis` | `1/s` | `(Y Distance, X Distance)` |

The in-memory arrays use `(x, y, time)` ordering to follow the Fortran declarations. `saver.py` transposes them when writing so the NetCDF file reproduces the dimension order associated with the Fortran NetCDF interface.

The file format is NetCDF 3 with 64-bit offsets (`NETCDF3_64BIT_OFFSET`).

## Fidelity notes

This is a direct translation, not yet the optimized NumPy implementation. Several choices are deliberate:

- Python loops are retained in the tendency solver for traceability to the Fortran source.
- The output arrays passed to `solve()` and `meshgrid2d()` are modified in place, corresponding to Fortran `intent(out)`.
- Copies are made when reading an old time level because a NumPy slice is normally a view, whereas the relevant Fortran assignments copy values.
- Periodic indexing is expressed explicitly instead of being replaced by `numpy.roll`.
- Constants and state arrays use `numpy.float64` as the counterpart of the supplied `real*8` declarations.

### Gradient multiplier retained from the source

The supplied Fortran sets:

```text
dx20 = dx / 2
dy20 = dy / 2
```

and multiplies centred differences by those quantities. The Python version preserves those expressions exactly. A conventional centred derivative usually multiplies by `1 / (2*dx)` or `1 / (2*dy)`. Changing this would alter the original numerical model, so it should be addressed only as a separate mathematical correction after comparison with the Fortran results.

## Memory and performance

Each full state array has:

```text
101 * 101 * 10001 = 102,020,201 float64 values
```

At eight bytes per value, each of `u`, `v`, and `h` requires approximately 816 MB, or about 2.45 GB for the three fields alone. Additional memory is needed for RK4 temporary arrays, NumPy, Python, and NetCDF buffers. A full run should therefore have at least 4 GB of available RAM, with more recommended.

The fidelity-first solver performs Python-level nested loops for four tendency evaluations per timestep. It will be substantially slower than compiled Fortran. A later optimized implementation can vectorize the periodic finite differences with NumPy, while this version remains the reference implementation for numerical comparison.

The model also prints one progress message for every timestep. For long runs, this can add output overhead and produce a large terminal log.

## Validation status

The five Python modules have been checked for:

- valid Python syntax
- consistent imports and function calls
- shared access to the arrays in `parameters.py`
- correct translation of the main timestep range
- valid RK4 output indexing
- periodic boundary wrapping
- initialization of coordinates and fields
- NetCDF dimension and variable consistency

A reduced-grid, short-duration integration test successfully completed initialization, RK4 stepping, and NetCDF output. This confirms software integration, but it is not a full numerical validation against the original Fortran output.

## Recommended numerical validation

Before treating the Python model as a scientific replacement for the Fortran program:

1. Run both implementations with an identical small grid and short time interval.
2. Compare `x`, `y`, `t`, `f`, and the initial `h` field exactly or at tight floating-point tolerances.
3. Compare all three fields after one RK4 step.
4. Compare later timesteps with absolute and relative error statistics.
5. Inspect conservation or diagnostic quantities relevant to the shallow-water model.
6. Investigate compiler-dependent details such as the precision of unsuffixed Fortran literals and the gradient multipliers noted above.

NumPy utilities such as `numpy.testing.assert_allclose` are suitable for these comparisons. Start with strict tolerances for initialization, then choose timestep tolerances based on observed floating-point differences and the Fortran compiler settings.

## License

No license was supplied with the source code. Add an appropriate license file before redistributing the project.
