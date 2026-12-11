"""PV budget diagnostic tests for the bounded TRSW model.

Run: python -m pytest -q test_pv_budget_closure.py
These verify derivative order, material advection, residual algebra and
NetCDF round-trip consistency. They do NOT assert that arbitrary synthetic
states solve the TRSW evolution equations or that production runs close.
"""
import numpy as np
import pytest
from netCDF4 import Dataset
import diagnostics as dg
import solid_wall_operators as op
from test_netcdf_diagnostic_consistency import sample_file  # noqa: F401


def test_saved_time_derivative_quadratic_exact_at_all_records():
    dt=.125
    t=np.arange(7)*dt
    x=np.arange(4)[:,None]
    y=np.arange(3)[None,:]
    q=t[:,None,None]**2*(1+x+y)+3*t[:,None,None]+x+y
    expected=2*t[:,None,None]*(1+x+y)+3
    np.testing.assert_allclose(dg.temporal_derivative(q,dt),expected,atol=2e-13)


def test_saved_time_derivative_second_order_including_endpoints():
    errors=[]
    for n in (21,41,81):
        t=np.linspace(0,1,n)
        q=np.exp(t)[:,None,None]
        e=np.max(np.abs(dg.temporal_derivative(q,t[1]-t[0])-q))
        errors.append(e)
    assert errors[0]/errors[1]>3.4,errors
    assert errors[1]/errors[2]>3.4,errors


@pytest.mark.parametrize('dt', [0., -1., np.inf, np.nan])
def test_invalid_time_step_rejected(dt):
    with pytest.raises(ValueError):
        dg.temporal_derivative(np.zeros((3,2,2)),dt)


def test_insufficient_time_records_rejected():
    with pytest.raises(ValueError,match='three'):
        dg.temporal_derivative(np.zeros((2,4,4)),.1)


def test_material_tendency_zero_velocity_equals_eulerian_tendency():
    nx,ny=12,9
    q=np.arange(nx)[:,None]+2*np.arange(ny)[None,:]
    qt=np.full((nx,ny),.25)
    u=np.zeros((nx+1,ny));v=np.zeros((nx,ny+1))
    np.testing.assert_allclose(dg.material_pv_tendency(qt,q,u,v,.1,.2),qt,atol=1e-14)


def test_material_tendency_matches_independent_linear_advection_interior():
    nx,ny=18,12;dx=.1;dy=.2
    x=(np.arange(nx)+.5)*dx;y=(np.arange(ny)+.5)*dy
    q=1+.3*x[:,None]-.4*y[None,:]
    qt=np.full((nx,ny),.07)
    u=np.full((nx+1,ny),.12);v=np.full((nx,ny+1),-.06)
    u[0]=u[-1]=0;v[:,0]=v[:,-1]=0
    result=dg.material_pv_tendency(qt,q,u,v,dx,dy)
    expected=.07+.12*.3+(-.06)*(-.4)
    np.testing.assert_allclose(result[2:-2,2:-2],expected,atol=2e-14)


def test_manufactured_material_pv_budget_closes_pointwise():
    nx,ny=14,11;dx=.1;dy=.15
    x=(np.arange(nx)+.5)*dx;y=(np.arange(ny)+.5)*dy
    q=1+.04*x[:,None]**2+.03*y[None,:]**2
    u=np.zeros((nx+1,ny));v=np.zeros((nx,ny+1))
    u[1:-1]=.03;v[:,1:-1]=-.02
    source=.001+np.outer(np.sin(x),np.cos(y))*.002
    advection=op.material_advection(q,u,v,dx,dy,trace=None)
    q_t=source-advection
    tendency=dg.material_pv_tendency(q_t,q,u,v,dx,dy)
    np.testing.assert_allclose(tendency-source,0,atol=1e-16)


def test_nonzero_manufactured_budget_error_detected():
    nx,ny=8,6
    q=np.ones((nx,ny));u=np.zeros((nx+1,ny));v=np.zeros((nx,ny+1))
    source=np.full((nx,ny),.01)
    tendency=dg.material_pv_tendency(np.zeros_like(q),q,u,v,.1,.2)
    residual=tendency-source
    np.testing.assert_allclose(residual,-.01)
    assert np.sqrt(np.mean(residual**2))==pytest.approx(.01)


def _field(ds,name,k):
    assert ds[name].dimensions==('time','y','x')
    return np.asarray(ds[name][k],dtype=float).T


def test_saved_pv_budget_fields_reconstruct_from_saved_states(sample_file):
    with Dataset(sample_file) as ds:
        times=np.asarray(ds['time'][:],dtype=float)
        dt=times[1]-times[0]
        q=np.asarray(ds['potential_vorticity'][:],dtype=float).transpose(0,2,1)
        qt=dg.temporal_derivative(q,dt)
        dx=float(ds['x'][1]-ds['x'][0]);dy=float(ds['y'][1]-ds['y'][0])
        for k in range(len(times)):
            u=np.asarray(ds['u'][k],dtype=float).T
            v=np.asarray(ds['v'][k],dtype=float).T
            material=dg.material_pv_tendency(qt[k],q[k],u,v,dx,dy)
            source=_field(ds,'pv_source',k)
            residual=material-source
            np.testing.assert_allclose(_field(ds,'material_pv_tendency',k),material,rtol=1e-10,atol=1e-11)
            np.testing.assert_allclose(_field(ds,'pv_budget_residual',k),residual,rtol=1e-10,atol=1e-11)
            for name,values in [('material_pv_tendency_rms',material),('pv_budget_residual_rms',residual)]:
                assert float(ds[name][k])==pytest.approx(np.sqrt(np.mean(values**2)),rel=1e-10,abs=1e-11)


def test_saved_output_cadence_affects_second_order_derivative():
    # Analytic q(t)=exp(t), comparing the same interior time t=0.5.
    errors=[]
    for dt in (.1,.05,.025):
        t=np.arange(round(1/dt)+1)*dt
        derivative=dg.temporal_derivative(np.exp(t)[:,None,None],dt)
        k=np.argmin(np.abs(t-.5))
        errors.append(abs(derivative[k,0,0]-np.exp(.5)))
    assert errors[0]/errors[1]>3.9
    assert errors[1]/errors[2]>3.9
