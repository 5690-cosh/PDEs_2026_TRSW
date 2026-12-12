"""Regression tests for the actual TRSW saver -> NetCDF -> reload contract.

Run: python -m pytest -q test_netcdf_diagnostic_consistency.py
Only a small synthetic history is written to pytest's temporary directory.
No production experiment is run, and no source module is modified.
"""

import numpy as np
import pytest
from netCDF4 import Dataset

import parameters as p
import saver
import solid_wall_operators as op


@pytest.fixture(scope="module")
def sample_file(tmp_path_factory):
    # Save and restore module-level configuration: saver uses parameters globals.
    nx, ny, nt = 12, 9, 3
    dx, dy = float(p.dx), float(p.dy)
    x = (np.arange(nx) + .5) * dx
    y = (np.arange(ny) + .5) * dy
    X, Y = np.meshgrid(x, y, indexing="ij")
    # Non-symmetric fields expose swapped x/y dimensions and sign errors.
    # Thermal anomaly vanishes at all physical walls: connected trace is C_theta.
    lx, ly = nx * dx, ny * dy
    C = float(p.C_theta)
    original = {}
    replacements = dict(nx=nx, ny=ny, nt=nt, x=x, y=y,
                        xu=np.arange(nx + 1) * dx,
                        yv=np.arange(ny + 1) * dy,
                        t=np.array([0., .1, .2]), overwrite=True)
    u = np.zeros((nx + 1, ny, nt))
    v = np.zeros((nx, ny + 1, nt))
    xi = np.empty((nx, ny, nt))
    gamma = np.empty_like(xi)
    for k in range(nt):
        D = float(p.D_ref) + .025 * np.sin(np.pi * X / lx) + .012 * Y / ly + .002 * k * X / lx
        theta = C + .04 * (1 + .1*k) * np.sin(np.pi * X/lx) * np.sin(np.pi * Y/ly)
        xi[:, :, k] = D - float(p.D_ref)
        gamma[:, :, k] = np.sqrt(theta)
        u[1:-1, :, k] = .003 * (k+1) * np.sin(np.pi*np.arange(1,nx)[:,None]/nx)
        v[:, 1:-1, k] = .002 * (k+1) * np.sin(np.pi*np.arange(1,ny)[None,:]/ny)
    replacements.update(u=u,v=v,xi=xi,gamma=gamma)
    for name, value in replacements.items():
        original[name] = getattr(p, name)
        setattr(p, name, value)
    path = tmp_path_factory.mktemp('trsw_netcdf') / 'synthetic_diagnostics.nc'
    try:
        saver.data_saver(path)
        yield path
    finally:
        for name, value in original.items():
            setattr(p, name, value)


def field(ds, name, k):
    """Read saved (time,y,x) and restore the model's internal (x,y)."""
    variable = ds.variables[name]
    assert variable.dimensions == ('time', 'y', 'x'), name
    return np.asarray(variable[k], dtype=float).T


def test_schema_and_time_coordinates(sample_file):
    with Dataset(sample_file) as ds:
        assert ds.data_model == 'NETCDF4'
        assert len(ds.dimensions['time']) == 3
        assert len(ds.dimensions['x']) == 12
        assert len(ds.dimensions['y']) == 9
        np.testing.assert_allclose(ds.variables['time'][:], [0.,.1,.2])
        for name in ('D','theta','D_x','D_y','theta_x','theta_y',
                     'grad_D_magnitude','grad_theta_magnitude',
                     'signed_jacobian','pv_source'):
            assert ds.variables[name].dtype == np.dtype('float64')
            assert ds.variables[name].dimensions == ('time','y','x')


@pytest.mark.parametrize('k', [0,1,2])
def test_saved_gradients_recomputed_from_saved_fields(sample_file,k):
    with Dataset(sample_file) as ds:
        D, theta = field(ds,'D',k),field(ds,'theta',k)
        dx = float(ds.variables['x'][1]-ds.variables['x'][0])
        dy = float(ds.variables['y'][1]-ds.variables['y'][0])
        # The fixed connected boundary trace is a run parameter, not the
        # first/last cell-centre value of theta.
        C = float(ds.getncattr('C_theta')) if 'C_theta' in ds.ncattrs() else float(p.C_theta)
        Dx,Dy=op.scalar_gradient(D,dx,dy)
        Tx,Ty=op.scalar_gradient_with_trace(theta,dx,dy,C)
        for name, expected in [('D_x',Dx),('D_y',Dy),
                               ('theta_x',Tx),('theta_y',Ty),
                               ('grad_D_magnitude',np.hypot(Dx,Dy)),
                               ('grad_theta_magnitude',np.hypot(Tx,Ty))]:
            np.testing.assert_allclose(field(ds,name,k),expected,rtol=2e-10,atol=2e-11,err_msg=name)


@pytest.mark.parametrize('k', [0,1,2])
def test_saved_jacobian_and_pv_source_independent_algebra(sample_file,k):
    with Dataset(sample_file) as ds:
        D=field(ds,'D',k)
        Dx,Dy=field(ds,'D_x',k),field(ds,'D_y',k)
        Tx,Ty=field(ds,'theta_x',k),field(ds,'theta_y',k)
        expected_J=Dx*Ty-Dy*Tx
        J=field(ds,'signed_jacobian',k)
        np.testing.assert_allclose(J,expected_J,rtol=2e-12,atol=2e-12)
        assert np.any(J>0) and np.any(J<0)
        source=field(ds,'pv_source',k)
        np.testing.assert_allclose(source,J/(2*D),rtol=2e-12,atol=2e-12)
        np.testing.assert_array_equal(np.sign(source),np.sign(J))


def test_scalar_rms_matches_saved_spatial_fields(sample_file):
    with Dataset(sample_file) as ds:
        for spatial,scalar in [('signed_jacobian','signed_jacobian_rms'),
                               ('pv_source','pv_source_rms')]:
            values=np.asarray(ds.variables[spatial][:],dtype=float)
            expected=np.sqrt(np.mean(values**2,axis=(1,2)))
            np.testing.assert_allclose(ds.variables[scalar][:],expected,rtol=2e-12,atol=2e-12)


def test_saved_state_algebra(sample_file):
    with Dataset(sample_file) as ds:
        for k in range(3):
            D=field(ds,'D',k)
            xi=field(ds,'xi',k)
            gamma=field(ds,'gamma',k)
            theta=field(ds,'theta',k)
            np.testing.assert_allclose(D,float(p.D_ref)+xi,rtol=1e-13,atol=1e-13)
            np.testing.assert_allclose(theta,gamma**2,rtol=1e-13,atol=1e-13)


def test_saver_rejects_nonuniform_time_spacing(tmp_path, monkeypatch):
    monkeypatch.setattr(p,'t',np.array([0.,.1,.25]))
    monkeypatch.setattr(p,'nt',3)
    with pytest.raises(ValueError,match='uniform saved-time spacing'):
        saver.data_saver(tmp_path/'should_not_write.nc')
