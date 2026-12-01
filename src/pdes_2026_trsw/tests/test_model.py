import numpy as np
from thermal_swe_model import ThermalShallowWater2D, periodic_mode


def model_small():
    return ThermalShallowWater2D(nx=24, ny=20, lx=24.0, ly=20.0, H0=10.0, cfl=0.25)


def test_constant_state_rhs_zero():
    m = model_small()
    eta = np.zeros((m.nx,m.ny)); theta=np.full_like(eta,1e-3)
    m.set_initial_fields(eta, theta_init=theta)
    rhs=m._rhs(m.eta,m.u,m.v,m.chi)
    for q in rhs: np.testing.assert_allclose(q,0.0,atol=1e-14)


def test_geometry_and_density():
    m=model_small(); eta=periodic_mode(m.X,m.Y,.2,1,0,m.lx,m.ly)
    theta=np.full_like(eta,1e-3)
    m.set_initial_fields(eta,theta_init=theta)
    np.testing.assert_allclose(m.thickness(),m.H0+eta-m.bottom)
    np.testing.assert_allclose(m.density(),m.rho_ref*(1-theta))


def test_mass_and_thermal_content_conservation_short_run():
    m=model_small()
    eta=periodic_mode(m.X,m.Y,.05,1,0,m.lx,m.ly)
    theta=1e-3+periodic_mode(m.X,m.Y,2e-5,0,1,m.lx,m.ly)
    m.set_initial_fields(eta,theta_init=theta)
    d0=m.compute_diagnostics(); m.run(t_end=.02,diag_interval=1,log_interval=9999); d1=m.compute_diagnostics()
    assert abs((d1['mass']-d0['mass'])/d0['mass']) < 1e-12
    assert abs((d1['thermal_content']-d0['thermal_content'])/d0['thermal_content']) < 1e-12


def test_static_bottom_and_rejection():
    m=model_small(); b=periodic_mode(m.X,m.Y,.1,1,1,m.lx,m.ly); m.set_bottom_topography(b)
    theta=np.full_like(b,1e-3); m.set_initial_fields(np.zeros_like(b),theta_init=theta)
    before=m.bottom.copy(); m.step_ssp_rk2(min(m.compute_dt(),.001)); np.testing.assert_array_equal(before,m.bottom)
    with np.testing.assert_raises(FloatingPointError):
        m.set_initial_fields(-m.H0*np.ones_like(b),theta_init=theta)


def test_alignment_orthogonal():
    m=model_small()
    eta=periodic_mode(m.X,m.Y,.1,1,0,m.lx,m.ly)
    theta=1e-3+periodic_mode(m.X,m.Y,1e-5,0,1,m.lx,m.ly)
    m.set_initial_fields(eta,theta_init=theta)
    d=m.compute_diagnostics()
    assert d['weighted_abs_sin_alpha'] > .999999
