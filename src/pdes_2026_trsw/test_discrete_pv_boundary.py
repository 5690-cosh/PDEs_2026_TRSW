"""Reproducible discrete PV and wall-operator audit for bounded TRSW.

Run from the project directory:
    python -m pytest -q test_discrete_pv_boundary.py

These are *instantaneous manufactured-state consistency tests*, not
convergence tests of an integrated cold-filament simulation. The smooth
fields obey zero normal velocity and a constant connected thermal trace.
No solver or operator source is modified.
"""
from contextlib import contextmanager
import numpy as np
import pytest
import parameters as p
import solid_wall_operators as op
import trsw_rk4 as rk
from analyse_pv_budget_rhs import budget


@contextmanager
def grid_parameters(n):
    names = ('nx', 'ny', 'dx', 'dy')
    old = {name: getattr(p, name) for name in names}
    try:
        p.nx = p.ny = n
        p.dx = p.dy = 2 * np.pi / n
        yield
    finally:
        for name, value in old.items():
            setattr(p, name, value)


def state(n):
    """Smooth fields with nonzero Jacobian and exact wall-normal zero."""
    h = 2*np.pi/n
    x = (np.arange(n)+.5)*h
    y = (np.arange(n)+.5)*h
    X,Y = np.meshgrid(x,y,indexing='ij')
    xu = np.arange(n+1)*h
    yv = np.arange(n+1)*h
    xi = .02*np.sin(X)*np.sin(Y)
    gamma = p.C_gamma + .015*np.sin(2*X)*np.sin(Y)
    u = .015*np.sin(xu[:,None])*np.sin(y[None,:])
    v = -.012*np.sin(x[:,None])*np.sin(yv[None,:])
    return u,v,xi,gamma


def residual(n):
    with grid_parameters(n):
        u,v,xi,gamma = state(n)
        return budget(u,v,xi,gamma,p.dx,p.dy)


def norm(a, strip=0):
    if strip:
        a = a[strip:-strip,strip:-strip]
    return float(np.sqrt(np.mean(a*a)))


def test_smooth_state_satisfies_wall_and_thermal_trace():
    with grid_parameters(32):
        u,v,xi,gamma = state(32)
        assert np.all(u[0]==0) and np.allclose(u[-1],0,atol=1e-16)
        assert np.all(v[:,0]==0) and np.allclose(v[:,-1],0,atol=1e-16)
        assert np.min(p.D_ref+xi)>0
        assert np.min(gamma)>0
        assert abs(gamma[0,0]-p.C_gamma)<.02  # cell centres are not wall values


def test_rhs_wall_normal_tendencies_are_zero():
    with grid_parameters(32):
        u,v,xi,gamma=state(32)
        ut,vt,Dt,gt=rk.solve(u,v,xi,gamma)
        np.testing.assert_array_equal(ut[[0,-1]],0)
        np.testing.assert_array_equal(vt[:,[0,-1]],0)
        assert abs(np.sum(Dt)*p.dx*p.dy)<1e-12


def test_pv_tendency_curl_linearity_and_chain_rule():
    with grid_parameters(32):
        u,v,xi,gamma=state(32)
        ut,vt,Dt,_=rk.solve(u,v,xi,gamma)
        zeta=op.relative_vorticity(u,v,p.dx,p.dy)
        zt=op.relative_vorticity(ut,vt,p.dx,p.dy)
        eps=1e-6
        fd=(op.relative_vorticity(u+eps*ut,v+eps*vt,p.dx,p.dy)-zeta)/eps
        np.testing.assert_allclose(fd,zt,atol=2e-10,rtol=2e-8)
        D=p.D_ref+xi
        q=(p.f0+p.epsilon*zeta)/D
        qt=p.epsilon*zt/D-q*Dt/D
        b=budget(u,v,xi,gamma,p.dx,p.dy)
        np.testing.assert_allclose(b['q_t_rhs'],qt,atol=1e-12)
        np.testing.assert_allclose(b['material_pv_tendency_rhs'],qt+b['pv_advection'],atol=1e-12)
        np.testing.assert_allclose(b['pv_budget_residual_rhs'],qt+b['pv_advection']-b['pv_source_rhs'],atol=1e-12)


def test_nontrivial_baroclinic_source_exists():
    b=residual(32)
    assert norm(b['pv_source_rhs'])>1e-5
    assert np.any(b['pv_source_rhs']>0)
    assert np.any(b['pv_source_rhs']<0)


def test_interior_second_order_rhs_residual():
    errors=[norm(residual(n)['pv_budget_residual_rhs'],2) for n in (16,32,64,128)]
    orders=np.log2(np.array(errors[:-1])/np.array(errors[1:]))
    assert np.all((orders>1.85)&(orders<2.15)), (errors,orders)


def test_full_domain_residual_converges_slower_than_interior():
    full=np.array([norm(residual(n)['pv_budget_residual_rhs']) for n in (16,32,64,128)])
    interior=np.array([norm(residual(n)['pv_budget_residual_rhs'],2) for n in (16,32,64,128)])
    assert np.all(np.diff(full)<0)
    assert np.all(full>interior)
    # Characterize the current implementation; do not demand second-order
    # full-domain convergence from its one-sided wall closures.
    order=np.log2(full[:-1]/full[1:])
    assert np.all((order>.3)&(order<1.0)),(full,order)


def test_boundary_strip_sensitivity():
    R=residual(64)['pv_budget_residual_rhs']
    errors=[norm(R,w) for w in (0,1,2,4,8)]
    assert errors[0]>20*errors[1]
    assert max(errors[1:])/min(errors[1:])<1.2


def test_first_cell_boundary_error_does_not_decrease_like_interior():
    values=[]
    for n in (32,64,128):
        R=residual(n)['pv_budget_residual_rhs']
        first=np.concatenate((R[0,:],R[-1,:],R[:,0],R[:,-1]))
        values.append(float(np.sqrt(np.mean(first**2))))
    # The wall-local error is much less convergent than the interior error.
    assert values[-1]>.2*values[0],values


def test_operator_component_rms_are_finite_and_nontrivial():
    b=residual(64)
    for key in ('q_t_rhs','pv_advection','material_pv_tendency_rhs',
                'pv_source_rhs','pv_budget_residual_rhs'):
        assert np.all(np.isfinite(b[key]))
    assert norm(b['q_t_rhs'])>0
    assert norm(b['pv_advection'])>0
    assert norm(b['pv_source_rhs'])>0
