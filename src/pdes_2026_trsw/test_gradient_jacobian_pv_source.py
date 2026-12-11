"""Focused bounded TRSW spatial-operator regression tests.

Run: python -m pytest -q test_gradient_jacobian_pv_source.py
Uses the real solid_wall_operators and diagnostics; no solver changes.
Arrays use (x,y) order, and scalar centres are half a grid cell from walls.
"""
import numpy as np
import pytest
import solid_wall_operators as op
import diagnostics as dg


def grid(n=32, lx=2.0, ly=3.0):
    dx, dy = lx / n, ly / n
    x = (np.arange(n) + 0.5) * dx
    y = (np.arange(n) + 0.5) * dy
    return np.meshgrid(x, y, indexing="ij"), dx, dy, lx, ly


def smooth_fields(n):
    (x, y), dx, dy, lx, ly = grid(n)
    # theta is exactly C on every physical wall, as required by the
    # fixed connected thermal trace; D has no prescribed wall trace.
    D = 1.7 + .15*x + .08*y + .03*x*y
    theta = 1.2 + .05*np.sin(np.pi*x/lx)*np.sin(np.pi*y/ly)
    Dx = .15 + .03*y
    Dy = .08 + .03*x
    Tx = .05*(np.pi/lx)*np.cos(np.pi*x/lx)*np.sin(np.pi*y/ly)
    Ty = .05*(np.pi/ly)*np.sin(np.pi*x/lx)*np.cos(np.pi*y/ly)
    return D, theta, (Dx,Dy,Tx,Ty), dx, dy


def test_constant_fields_have_zero_gradients_jacobian_and_source():
    D = np.full((16, 20), 1.5)
    theta = np.full_like(D, 1.2)
    dx, dy = .125, .15
    gx, gy = op.scalar_gradient(D, dx, dy)
    tx, ty = op.scalar_gradient_with_trace(theta, dx, dy, 1.2)
    for a in (gx,gy,tx,ty):
        np.testing.assert_allclose(a, 0, atol=2e-13)
    J = op.signed_jacobian(D,theta,dx,dy,1.2)
    np.testing.assert_allclose(J, 0, atol=2e-13)
    np.testing.assert_allclose(op.pv_source(J,D), 0, atol=2e-13)


def test_generic_gradient_exact_on_affine_field_including_walls():
    (x,y), dx,dy,_,_ = grid(20)
    D = 1. + .3*x - .7*y
    Dx,Dy = op.scalar_gradient(D,dx,dy)
    np.testing.assert_allclose(Dx, .3, atol=1e-12)
    np.testing.assert_allclose(Dy,-.7, atol=1e-12)


def test_fixed_trace_gradient_second_order_on_smooth_boundary_compatible_field():
    errors=[]
    for n in (24,48,96):
        D,theta,(_,_,Tx,Ty),dx,dy=smooth_fields(n)
        gx,gy=op.scalar_gradient_with_trace(theta,dx,dy,1.2)
        errors.append(np.sqrt(np.mean((gx-Tx)**2+(gy-Ty)**2)))
    assert errors[0] / errors[1] > 3.5, errors
    assert errors[1] / errors[2] > 3.5, errors


def test_jacobian_matches_analytic_field_and_converges_second_order():
    errors=[]
    for n in (24,48,96):
        D,theta,(Dx,Dy,Tx,Ty),dx,dy=smooth_fields(n)
        exact=Dx*Ty-Dy*Tx
        got=op.signed_jacobian(D,theta,dx,dy,1.2)
        errors.append(np.sqrt(np.mean((got-exact)**2)))
    assert errors[0]/errors[1] > 3.5, errors
    assert errors[1]/errors[2] > 3.5, errors


def test_jacobian_orientation_reverses_sign_on_swapping_fields_in_interior():
    # Constant-trace closure is not symmetric: use interior cells where
    # both gradients use the same centred difference operator.
    (x,y),dx,dy,_,_=grid(20)
    D=1.5+.1*x+.2*y
    theta=1.1+.03*x*y
    J1=op.signed_jacobian(D,theta,dx,dy,1.1)
    J2=op.signed_jacobian(theta,D,dx,dy,1.5)
    np.testing.assert_allclose(J1[1:-1,1:-1],-J2[1:-1,1:-1],atol=1e-12)


def test_parallel_gradients_produce_zero_interior_jacobian():
    (x,y),dx,dy,_,_=grid(24)
    D=1.3+.08*x+.04*y
    theta=1.2+2*(D-1.3)
    J=op.signed_jacobian(D,theta,dx,dy,1.2)
    np.testing.assert_allclose(J[1:-1,1:-1],0,atol=1e-12)


def test_pv_source_exact_formula_sign_and_thickness_scaling():
    J=np.array([[.2,-.4],[0.,.8]])
    D=np.array([[1.,2.],[.5,4.]])
    expected=np.array([[.1,-.1],[0.,.1]])
    np.testing.assert_allclose(op.pv_source(J,D),expected,atol=1e-15)
    np.testing.assert_allclose(dg.pv_source(J,D),expected,atol=1e-15)
    np.testing.assert_allclose(op.pv_source(J,2*D),expected/2,atol=1e-15)


def test_diagnostic_pipeline_matches_operator_and_analytic_pv_source():
    D,theta,(Dx,Dy,Tx,Ty),dx,dy=smooth_fields(64)
    J=dg.signed_jacobian(D,theta,dx,dy,theta_trace=1.2)
    expected=op.signed_jacobian(D,theta,dx,dy,1.2)
    np.testing.assert_allclose(J,expected,atol=1e-14)
    np.testing.assert_allclose(dg.pv_source(J,D),expected/(2*D),atol=1e-14)
    exact_source=(Dx*Ty-Dy*Tx)/(2*D)
    assert np.sqrt(np.mean((dg.pv_source(J,D)-exact_source)**2)) < 2e-5


@pytest.mark.parametrize('bad_D', [0.,-.01])
def test_pv_source_rejects_nonpositive_depth(bad_D):
    with pytest.raises(ValueError,match='positive'):
        op.pv_source(np.ones((3,3)),np.full((3,3),bad_D))


def test_jacobian_rejects_incompatible_shapes():
    with pytest.raises(ValueError,match='shape'):
        op.signed_jacobian(np.ones((8,8)),np.ones((7,8)),.1,.1,1.)


def test_pv_source_rejects_incompatible_shapes():
    with pytest.raises(ValueError,match='shape'):
        op.pv_source(np.ones((8,8)),np.ones((8,7)))
