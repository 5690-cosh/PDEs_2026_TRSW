TRSW energy diagnostics integration
===================================
Replace diagnostics.py, saver.py and main.py in your existing project with the
versions in this archive. Add plot_energy.py alongside them. Keep your current
parameters.py, initializer.py, trsw_rk4.py and solid_wall_operators.py.

The attached configuration selects S2_B1, nx=256, dt=0.0025, t_end=24.
Edit parameters.py case_id and other settings deliberately before running.

Run simulation (requires the rest of your TRSW package):
  python main.py

Plot energy from saved NetCDF:
  python plot_energy.py --input experiments/S2_B1/nx256_dt0p0025_save010/trsw_S2_B1.nc --output energy_S2_B1.png

Saved time-series variables:
  energy_kinetic, energy_thermal, energy_total,
  available_potential_energy_proxy, energy_drift, energy_relative_drift.

The model total energy remains E_K + E_thermal. The APE proxy uses fixed
C_gamma and (D-D_ref)^2; it is not rigorous APE for variable buoyancy and
must not be added to total energy.

Validation: synthetic energy and NetCDF round-trip tests, plus plotting smoke
test passed. Full production run not tested because solid_wall_operators.py
was not attached.
