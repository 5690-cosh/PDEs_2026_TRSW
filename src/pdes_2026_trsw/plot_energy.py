"""Plot TRSW saved energy components and relative conservation drift.

Example:
 python plot_energy.py --input experiments/S0_B1/nx256_dt0p0025_save010/trsw_S0_B1.nc --output energy_S0_B1.png
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from netCDF4 import Dataset


def plot_energy(netcdf_path, output_path):
    with Dataset(netcdf_path) as ds:
        required = ('time', 'energy_kinetic', 'energy_thermal', 'energy_total')
        missing = [name for name in required if name not in ds.variables]
        if missing:
            raise ValueError(f'Missing NetCDF energy variables: {missing}')
        t = np.asarray(ds.variables['time'][:], dtype=float)
        data = {name: np.asarray(ds.variables[name][:], dtype=float)
                for name in required[1:]}
        if 'energy_relative_drift' in ds.variables:
            drift = np.asarray(ds.variables['energy_relative_drift'][:], dtype=float)
        else:
            E0 = data['energy_total'][0]
            if E0 == 0:
                raise ValueError('Cannot normalize zero initial total energy')
            drift = (data['energy_total'] - E0) / E0
        proxy = (np.asarray(ds.variables['available_potential_energy_proxy'][:], dtype=float)
                 if 'available_potential_energy_proxy' in ds.variables else None)
        case = getattr(ds, 'case_id', Path(netcdf_path).stem)
    for name, values in [*data.items(), ('drift', drift)]:
        if values.shape != t.shape or not np.all(np.isfinite(values)):
            raise ValueError(f'Invalid {name} time series')
    if proxy is not None and (proxy.shape != t.shape or not np.all(np.isfinite(proxy))):
        raise ValueError('Invalid available-potential-energy proxy')
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True, constrained_layout=True)
    ax = axes[0]
    ax.plot(t, data['energy_kinetic'], label='Kinetic energy')
    ax.plot(t, data['energy_thermal'], label='Thermal/potential energy')
    ax.plot(t, data['energy_total'], label='Total energy', linewidth=2)
    ax.set_ylabel('Energy'); ax.legend(); ax.grid(alpha=.25)
    ax = axes[1]
    ax.plot(t, data['energy_kinetic'], label='Kinetic energy')
    if proxy is not None:
        ax.plot(t, proxy, label='Free-surface APE proxy (not part of total)')
    ax.set_ylabel('Perturbation diagnostics'); ax.legend(); ax.grid(alpha=.25)
    ax = axes[2]
    ax.plot(t, drift, label='(E(t) - E(0)) / E(0)')
    ax.axhline(0, color='black', linewidth=.8)
    ax.set_xlabel('Time'); ax.set_ylabel('Relative total-energy drift')
    ax.grid(alpha=.25); ax.legend()
    fig.suptitle(f'{case}: TRSW energy diagnostics')
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='TRSW NetCDF file')
    parser.add_argument('--output', help='PNG path (default: alongside NetCDF)')
    args = parser.parse_args()
    output = args.output or str(Path(args.input).with_name('energy_timeseries.png'))
    print(plot_energy(args.input, output))


if __name__ == '__main__':
    main()
