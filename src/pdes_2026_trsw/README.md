# Vectorized NumPy Shallow-Water Solver

This package is the NumPy-oriented translation of the supplied Fortran 95 shallow-water model. The scientific expressions come directly from the Fortran sources; the earlier fidelity-first Python translation was used only for comparison.

## Files

- `parameters.py`: constants and shared arrays from `parameters.f95`
- `initializer.py`: vectorized coordinates, mesh, Coriolis field, and initial state from `initializer.f95`
- `swe_rk4.py`: vectorized periodic finite differences and RK4 from the solver Fortran
- `saver.py`: NetCDF writer from `saver.f95`
- `main.py`: program flow from `main.f95`
- `requirements.txt`: runtime dependencies

## Install and run

```bash
python -m pip install -r requirements.txt
python main.py
```

The default output is `datas_large_rotation.nc`. The saver uses no-clobber mode and will not overwrite an existing file.

## Numerical correspondence

- `float64` represents the supplied `real*8` values.
- `numpy.roll` implements periodic backward and forward neighbours.
- RK4 is unchanged, but `rk4(ts)` uses normal zero-based NumPy time indices.
- The supplied expressions `dx20 = dx/2` and `dy20 = dy/2` are preserved exactly. They have not been replaced by conventional centered-derivative factors.
- Literal Fortran `SPREAD` semantics are retained in `meshgrid2d`; the supplied source requires the square grid `nx == ny`.
- NetCDF data are transposed from in-memory `(x, y, time)` to on-disk `(time, y, x)` to match the Fortran NetCDF interface.

## Resource note

The full arrays `u`, `v`, and `h` require about 2.45 GB combined at the default dimensions, excluding temporaries and runtime overhead. Use a machine with comfortably more than 4 GB of free memory.
