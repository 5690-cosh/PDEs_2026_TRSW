"""Warm-MHW nine-case initialization acceptance tests.

These tests reload parameters/initializer for each case_id so that the
single-selector configuration path is exercised exactly as a real run would
be configured, without changing the model implementation.
"""

from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
CASES = tuple(f"S{s}_B{b}" for s in range(3) for b in range(3))
SURFACE_AMPLITUDE = {"S0": 0.0, "S1": 0.005, "S2": 0.010}
DELTA_N = {"B0": None, "B1": 0.40, "B2": 0.20}


def _run_case(case_id, body):
    """Execute one case in an isolated interpreter with only case_id edited."""
    source = (ROOT / "parameters.py").read_text()
    source = source.replace(
        'case_id = "S0_B0"',
        f'case_id = "{case_id}"',
        1,
    )
    prelude = "\n".join((
        "import sys, types",
        "import numpy as np",
        'module = types.ModuleType("parameters")',
        f"module.__file__ = {str(ROOT / 'parameters.py')!r}",
        f"exec({source!r}, module.__dict__)",
        'sys.modules["parameters"] = module',
        "import initializer as initmod",
        "p = module",
    ))
    script = prelude + "\n" + textwrap.dedent(body)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        pytest.fail(
            f"isolated {case_id} check failed:\nSTDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )


@pytest.mark.parametrize("case_id", CASES)
def test_all_nine_case_ids_map_to_authoritative_factors(case_id):
    surface, buoyancy = case_id.split("_")
    expected_amp = SURFACE_AMPLITUDE[surface]
    expected_delta = DELTA_N[buoyancy]
    body = f"""
assert p.case_id == {case_id!r}
assert p.surface_mode == {surface!r}
assert p.buoyancy_mode == {buoyancy!r}
assert p.xi_amplitude == {expected_amp!r}
assert p.filament_active is {buoyancy != 'B0'}
"""
    if expected_delta is None:
        body += "assert p.filament_delta_n is None\n"
    else:
        body += f"assert p.filament_delta_n == {expected_delta!r}\n"
    _run_case(case_id, body)


@pytest.mark.parametrize("case_id", CASES)
def test_all_nine_initial_states_are_admissible_and_correct(case_id):
    surface, buoyancy = case_id.split("_")
    expected_amp = SURFACE_AMPLITUDE[surface]
    body = f"""
xi0 = initmod.initial_free_surface()
theta_rho0, mask = initmod.initial_theta_rho(return_mask=True)
gamma0 = initmod.thermal_initial_condition(theta_rho0)
D0 = p.D_ref + xi0
assert xi0.shape == (p.nx, p.ny)
assert theta_rho0.shape == (p.nx, p.ny)
assert gamma0.shape == (p.nx, p.ny)
assert np.all(np.isfinite(D0)) and np.all(D0 > 0.0)
assert np.all(np.isfinite(theta_rho0)) and np.all(theta_rho0 > 0.0)
assert np.all(np.isfinite(gamma0)) and np.all(gamma0 >= 0.0)
expected_xi = {expected_amp!r} * np.exp(-(p.xx**2 + p.yy**2) / p.xi_sigma**2)
assert np.array_equal(xi0, expected_xi)
assert np.allclose(gamma0**2, theta_rho0 / p.Fr**2, rtol=0.0, atol=5e-15)
"""
    if surface == "S0":
        body += "assert np.array_equal(xi0, np.zeros_like(xi0))\n"
    if buoyancy == "B0":
        body += """
assert np.array_equal(theta_rho0, np.full_like(theta_rho0, p.theta_rho_ambient))
assert p.filament_delta_n is None
"""
    else:
        body += """
assert np.isclose(initmod.filament_mask(0.0, 0.0), 1.0, rtol=0.0, atol=1e-14)
assert initmod.geometric_boundary_tail_max() <= p.tau_tail
centre_theta = p.theta_rho_ambient + p.delta_theta_rho * initmod.filament_mask(0.0, 0.0)
assert np.isclose(centre_theta, p.theta_rho_mhw, rtol=0.0, atol=1e-14)
assert centre_theta > p.theta_rho_ambient
"""
    _run_case(case_id, body)


def test_surface_factor_isolation():
    for buoyancy in ("B0", "B1", "B2"):
        body = """
assert p.xi_sigma == 0.75
assert p.filament_length == 3.5
assert p.filament_width == 1.2
assert p.filament_delta_s == 0.30
assert p.theta_rho_mhw == 0.010
assert np.isclose(p.theta_rho_ambient, 0.009, rtol=0.0, atol=1e-15)
assert np.isclose(p.delta_theta_rho, 0.001, rtol=0.0, atol=1e-15)
assert np.isclose(p.rho_mhw, 1014.750, rtol=0.0, atol=1e-12)
assert np.isclose(p.rho_ambient, 1015.775, rtol=0.0, atol=1e-12)
assert np.isclose(p.ambient_minus_mhw_density, 1.025, rtol=0.0, atol=1e-12)
assert np.isclose(p.theta_rho_ref, p.theta_rho_ambient, rtol=0.0, atol=1e-15)
"""
        for surface in ("S0", "S1", "S2"):
            _run_case(f"{surface}_{buoyancy}", body)


def test_buoyancy_factor_isolation_and_authoritative_geometry():
    for surface in ("S0", "S1", "S2"):
        common = """
assert p.filament_center_x == 0.0
assert p.filament_center_y == 0.0
assert p.filament_orientation == 0.0
assert p.filament_length == 3.5
assert p.filament_width == 1.2
assert p.filament_delta_s == 0.30
assert p.filament_x1 == -1.75 and p.filament_x2 == 1.75
assert p.filament_y1 == -0.60 and p.filament_y2 == 0.60
assert p.theta_rho_mhw == 0.010
assert np.isclose(p.theta_rho_ambient, 0.009, rtol=0.0, atol=1e-15)
assert np.isclose(p.delta_theta_rho, 0.001, rtol=0.0, atol=1e-15)
assert p.theta_rho_mhw > p.theta_rho_ambient
"""
        _run_case(f"{surface}_B0", common + "assert p.filament_delta_n is None\n")
        _run_case(f"{surface}_B1", common + "assert p.filament_delta_n == 0.40\n")
        _run_case(f"{surface}_B2", common + "assert p.filament_delta_n == 0.20\n")
