"""Export TRSW PV-budget diagnostics from NetCDF to uploadable CSV files.

Examples
--------
python export_pv_budget.py --input experiments/S0_B1/nx256_dt0p0025_save010/trsw_S0_B1.nc
python export_pv_budget.py --input run.nc --output S0_B1_pv_budget.csv --regions --boundary-cells 4

Regional masks are geometric diagnostics, NOT tracked material regions:
- boundary: cells within --boundary-cells of any domain edge
- central: central rectangle with half-width --central-fraction of domain extent
- remainder: cells in neither region (regions are mutually exclusive)
The central rectangle is only a proxy for a filament neighbourhood.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np
from netCDF4 import Dataset

SERIES = ('pv_source_rms', 'material_pv_tendency_rms', 'pv_budget_residual_rms')
FIELDS = ('pv_source', 'material_pv_tendency', 'pv_budget_residual')


def _read(ds, name, shape=None):
    if name not in ds.variables:
        raise ValueError(f"Missing NetCDF variable {name!r}; available: {', '.join(ds.variables)}")
    arr = np.ma.asarray(ds.variables[name][:])
    if np.ma.is_masked(arr) and np.any(np.ma.getmaskarray(arr)):
        raise ValueError(f"{name} contains missing or masked data")
    a = np.asarray(arr, dtype=float)
    if (shape is not None and a.shape != shape) or not np.all(np.isfinite(a)):
        raise ValueError(f"Invalid shape or nonfinite values for {name}: {a.shape}")
    return a


def _ratio(numerator, denominator, floor):
    """Return NaN when source is too small; do not report misleading ratios."""
    out = np.full(np.shape(numerator), np.nan, dtype=float)
    np.divide(numerator, denominator, out=out, where=denominator > floor)
    return out


def _write(path, headers, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    return path


def _regions(ny, nx, boundary_cells, central_fraction):
    if boundary_cells < 1 or 2 * boundary_cells >= min(ny, nx):
        raise ValueError('boundary-cells must be >=1 and less than half the smaller grid dimension')
    if not 0 < central_fraction < .5:
        raise ValueError('central-fraction must be between 0 and 0.5')
    yy, xx = np.indices((ny, nx))
    boundary = ((xx < boundary_cells) | (xx >= nx - boundary_cells) |
                (yy < boundary_cells) | (yy >= ny - boundary_cells))
    centre = ((np.abs((xx + .5) / nx - .5) <= central_fraction) &
              (np.abs((yy + .5) / ny - .5) <= central_fraction) & ~boundary)
    return {'full_domain': np.ones((ny, nx), dtype=bool),
            'boundary': boundary, 'central_proxy': centre,
            'other_interior': ~(boundary | centre)}


def export(input_path, output=None, regions=False, region_output=None,
           boundary_cells=4, central_fraction=.30,
           relative_floor=1e-12, absolute_floor=0.0):
    """Export global RMS history, and optionally spatially reduced regional history.

    Ratios are undefined (CSV empty cell) when source RMS <=
    max(absolute_floor, relative_floor * max_t source RMS).
    """
    if not (np.isfinite(relative_floor) and relative_floor >= 0 and
            np.isfinite(absolute_floor) and absolute_floor >= 0):
        raise ValueError('Floors must be finite and nonnegative')
    input_path = Path(input_path)
    output = Path(output) if output else input_path.with_name(input_path.stem + '_pv_budget.csv')
    region_output = (Path(region_output) if region_output else
                     output.with_name(output.stem + '_regions.csv'))
    with Dataset(input_path, 'r') as ds:
        t = _read(ds, 'time')
        if t.ndim != 1 or t.size == 0 or np.any(np.diff(t) <= 0):
            raise ValueError('time must be a nonempty, strictly increasing 1D array')
        vals = {name: _read(ds, name, t.shape) for name in SERIES}
        if any(np.any(v < 0) for v in vals.values()):
            raise ValueError('RMS quantities must be nonnegative')
        source = vals['pv_source_rms']
        floor = max(absolute_floor, relative_floor * float(np.max(source)))
        ratio = _ratio(vals['pv_budget_residual_rms'], source, floor)
        headers = ('time', *SERIES, 'normalized_pv_budget_residual',
                   'source_rms_threshold', 'normalized_residual_defined')
        rows = ((float(t[k]), *(float(vals[n][k]) for n in SERIES),
                 float(ratio[k]) if np.isfinite(ratio[k]) else '',
                 floor, int(np.isfinite(ratio[k]))) for k in range(t.size))
        _write(output, headers, rows)
        regional_path = None
        if regions:
            fields = {name: _read(ds, name) for name in FIELDS}
            shape = fields['pv_source'].shape
            if len(shape) != 3 or shape[0] != len(t):
                raise ValueError('PV spatial fields must have shape (time,y,x)')
            for name, a in fields.items():
                if a.shape != shape:
                    raise ValueError(f'{name} shape differs from pv_source: {a.shape}')
            masks = _regions(shape[1], shape[2], boundary_cells, central_fraction)
            # Compute thresholds independently per region using its own source scale.
            region_rows = []
            for region, mask in masks.items():
                if not np.any(mask):
                    continue
                rms = {name: np.sqrt(np.mean(a[:, mask]**2, axis=1))
                       for name, a in fields.items()}
                s = rms['pv_source']
                rfloor = max(absolute_floor, relative_floor * float(np.max(s)))
                rratio = _ratio(rms['pv_budget_residual'], s, rfloor)
                for k in range(len(t)):
                    region_rows.append((float(t[k]), region, int(mask.sum()),
                        *(float(rms[n][k]) for n in FIELDS),
                        float(rratio[k]) if np.isfinite(rratio[k]) else '',
                        rfloor, int(np.isfinite(rratio[k]))))
            region_headers = ('time', 'region', 'n_cells', 'pv_source_rms',
                              'material_pv_tendency_rms', 'pv_budget_residual_rms',
                              'normalized_pv_budget_residual',
                              'source_rms_threshold', 'normalized_residual_defined')
            regional_path = _write(region_output, region_headers, region_rows)
    return output, regional_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', required=True, help='Existing TRSW NetCDF dataset')
    parser.add_argument('--output', help='Global CSV path (default: beside NetCDF)')
    parser.add_argument('--regions', action='store_true', help='Also export regional RMS values')
    parser.add_argument('--region-output', help='Regional CSV path')
    parser.add_argument('--boundary-cells', type=int, default=4)
    parser.add_argument('--central-fraction', type=float, default=.30)
    parser.add_argument('--relative-floor', type=float, default=1e-12)
    parser.add_argument('--absolute-floor', type=float, default=0.)
    args = parser.parse_args()
    try:
        global_csv, regional_csv = export(args.input, args.output, args.regions,
            args.region_output, args.boundary_cells, args.central_fraction,
            args.relative_floor, args.absolute_floor)
    except (OSError, ValueError) as exc:
        parser.exit(2, f'PV budget export failed: {exc}\n')
    print(f'Global PV budget: {global_csv}')
    if regional_csv:
        print(f'Regional PV budget: {regional_csv}')


if __name__ == '__main__':
    main()
