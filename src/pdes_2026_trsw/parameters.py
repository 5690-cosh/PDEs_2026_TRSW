"""
Configuration, experiment selection, grid construction, and retained-state
storage for the bounded TRSW model.

Manual workflow
---------------
Before each primary run, edit only ``case_id`` in the clearly marked
EXPERIMENT SETTINGS block. The surface and buoyancy modes, and all
case-dependent numerical values, are derived from that single identifier.

The model contract is unchanged:
    prognostic state = (u, v, xi, gamma)
    D = D_ref + xi
    theta = gamma**2
    theta_rho = Fr**2 * theta
    f = f0 = constant

Array ordering remains:
    scalar fields : (x, y, saved_time)
    u             : (x_u, y, saved_time)
    v             : (x, y_v, saved_time)

Important storage change
------------------------
Only retained output states are allocated here. The RK4 integrator still
advances every ``dt``; ``save_every`` controls which completed states are
copied into these histories. The regenerated main.py and trsw_rk4.py must
therefore use a rolling/current integration state rather than treating the
saved-record index as the RK4-step index.
"""

from pathlib import Path
import numpy as np


# =====================================================================
# EXPERIMENT SETTINGS -- EDIT THESE BEFORE EACH RUN
# =====================================================================
# Select exactly one of the nine frozen scientific cases.  This is the
# only scientific selector that should be edited between primary runs.
case_id = "S1_B0"

# Numerical rerun controls. These are common to the nine primary cases,
# but may be changed deliberately for convergence studies.
nx = 128
ny = 128
dt = np.float64(0.0025)
t_end = np.float64(10.0)
save_every = 10

# Output protection. main.py/saver.py will enforce this setting.
overwrite = False


# =====================================================================
# Selector validation and case-dependent mappings
# =====================================================================
_VALID_SURFACE_MODES = ("S0", "S1", "S2")
_VALID_BUOYANCY_MODES = ("B0", "B1", "B2")
_VALID_CASE_IDS = tuple(
    f"{surface}_{buoyancy}"
    for surface in _VALID_SURFACE_MODES
    for buoyancy in _VALID_BUOYANCY_MODES
)

if not isinstance(case_id, str):
    raise TypeError("case_id must be a string.")
if case_id not in _VALID_CASE_IDS:
    raise ValueError(
        f"case_id must be one of {_VALID_CASE_IDS}; got {case_id!r}."
    )

# Derived selectors.  Do not edit these independently.
surface_mode, buoyancy_mode = case_id.split("_")

_SURFACE_AMPLITUDES = {
    "S0": 0.0,
    "S1": 0.005,
    "S2": 0.010,
}

_BUOYANCY_TRANSITION_SCALES = {
    "B1": 0.40,
    "B2": 0.20,
}

xi_amplitude = np.float64(_SURFACE_AMPLITUDES[surface_mode])
filament_active = buoyancy_mode != "B0"
filament_delta_n = (
    np.float64(_BUOYANCY_TRANSITION_SCALES[buoyancy_mode])
    if filament_active
    else None
)


# =====================================================================
# Bounded rectangular basin
# =====================================================================
xmin = -np.pi
xmax = np.pi
ymin = -np.pi
ymax = np.pi
Lx = xmax - xmin
Ly = ymax - ymin

if not isinstance(nx, (int, np.integer)) or isinstance(nx, (bool, np.bool_)):
    raise TypeError("nx must be an integer.")
if not isinstance(ny, (int, np.integer)) or isinstance(ny, (bool, np.bool_)):
    raise TypeError("ny must be an integer.")
if nx < 3 or ny < 3:
    raise ValueError("The bounded operators require at least 3 x 3 cells.")

dx = Lx / nx
dy = Ly / ny


# =====================================================================
# Bounded Arakawa C-grid coordinates
# =====================================================================
x = xmin + (np.arange(nx, dtype=float) + 0.5) * dx
y = ymin + (np.arange(ny, dtype=float) + 0.5) * dy

xu = xmin + np.arange(nx + 1, dtype=float) * dx
yv = ymin + np.arange(ny + 1, dtype=float) * dy

xx, yy = np.meshgrid(x, y, indexing="ij")


# =====================================================================
# Frozen nondimensional physical parameters
# =====================================================================
epsilon = np.float64(0.1)
Fr = np.float64(0.1)
f0 = np.float64(1.0)
D_ref = np.float64(1.0)
rho_ref = np.float64(1025.0)

for _name, _value in (
    ("epsilon", epsilon),
    ("Fr", Fr),
    ("f0", f0),
    ("D_ref", D_ref),
    ("rho_ref", rho_ref),
):
    if not np.isfinite(_value):
        raise ValueError(f"{_name} must be finite.")

if epsilon <= 0.0:
    raise ValueError("epsilon must be positive.")
if Fr <= 0.0:
    raise ValueError("Fr must be positive.")
if D_ref <= 0.0:
    raise ValueError("D_ref must be positive.")
if rho_ref <= 0.0:
    raise ValueError("rho_ref must be positive.")


# =====================================================================
# Time integration and retained-output cadence
# =====================================================================
if not np.isfinite(dt) or dt <= 0.0:
    raise ValueError("dt must be positive and finite.")
if not np.isfinite(t_end) or t_end <= 0.0:
    raise ValueError("t_end must be positive and finite.")
if (
    not isinstance(save_every, (int, np.integer))
    or isinstance(save_every, (bool, np.bool_))
    or save_every <= 0
):
    raise ValueError("save_every must be a positive integer.")

_step_count_real = float(t_end / dt)
n_steps = int(round(_step_count_real))
if not np.isclose(_step_count_real, n_steps, rtol=0.0, atol=1.0e-12):
    raise ValueError("t_end must be an integer multiple of dt.")
if n_steps % save_every != 0:
    raise ValueError(
        "save_every must divide n_steps exactly so that the final state "
        "is retained."
    )

integration_time = dt * np.arange(n_steps + 1, dtype=float)

saved_step_indices = np.arange(
    0,
    n_steps + 1,
    save_every,
    dtype=int,
)
t_saved = dt * saved_step_indices.astype(float)
n_saved_records = int(saved_step_indices.size)
dt_save = np.float64(save_every * dt)

# Compatibility aliases. Here nt is the retained-record count.
nt = n_saved_records
t = t_saved
tend = t_end

# Expressed in RK4 steps, not retained-record indices.
terminal_diagnostic_interval = 20


# =====================================================================
# Frozen free-surface geometry
# =====================================================================
xi_center_x = np.float64(0.0)
xi_center_y = np.float64(0.0)
xi_sigma = np.float64(0.75)

if not np.isfinite(xi_sigma) or xi_sigma <= 0.0:
    raise ValueError("xi_sigma must be positive and finite.")
if xi_amplitude < 0.0 or not np.isfinite(xi_amplitude):
    raise ValueError(
        "The selected Gaussian amplitude must be finite and non-negative."
    )


# =====================================================================
# Authoritative marine-heatwave relative-density states
# =====================================================================
# The localized filament represents warm marine-heatwave water, while
# the reference/background state is the colder ambient ocean. The
# scientific contrast is prescribed directly in theta_rho space.
theta_rho_mhw = np.float64(0.010)
delta_theta_rho = np.float64(0.001)
theta_rho_ambient = np.float64(
    theta_rho_mhw - delta_theta_rho
)

# Corresponding dimensional densities, retained for interpretation and
# consistency checks.
rho_mhw = np.float64(
    rho_ref * (1.0 - theta_rho_mhw)
)
rho_ambient = np.float64(
    rho_ref * (1.0 - theta_rho_ambient)
)
ambient_minus_mhw_density = np.float64(
    rho_ambient - rho_mhw
)

# Temporary compatibility aliases for modules that still use the old
# warm/cold names while files are updated one at a time.
theta_rho_warm = theta_rho_mhw
theta_rho_cold = theta_rho_ambient
rho_warm = rho_mhw
rho_cold = rho_ambient

if not (0.0 < theta_rho_ambient < theta_rho_mhw < 1.0):
    raise ValueError(
        "Required MHW/ambient ordering failed: "
        "0 < theta_rho_ambient < theta_rho_mhw < 1."
    )
if not (rho_mhw < rho_ambient < rho_ref):
    raise ValueError(
        "Required density ordering failed: "
        "rho_mhw < rho_ambient < rho_ref."
    )
if not np.isclose(
    delta_theta_rho,
    ambient_minus_mhw_density / rho_ref,
    rtol=0.0,
    atol=1.0e-15,
):
    raise ValueError(
        "The MHW-to-ambient density and theta_rho contrasts disagree."
    )

# Cold ambient water is the connected/reference thermal state.
theta_rho_ref = theta_rho_ambient


# =====================================================================
# Frozen finite, x-aligned double-tanh filament geometry
# =====================================================================
filament_center_x = np.float64(0.0)
filament_center_y = np.float64(0.0)
filament_orientation = np.float64(0.0)
filament_length = np.float64(3.5)
filament_width = np.float64(1.2)
filament_delta_s = np.float64(0.30)
tau_tail = np.float64(1.0e-4)

for _name, _value in (
    ("filament_length", filament_length),
    ("filament_width", filament_width),
    ("filament_delta_s", filament_delta_s),
    ("tau_tail", tau_tail),
):
    if not np.isfinite(_value) or _value <= 0.0:
        raise ValueError(
            f"{_name} must be positive and finite."
        )

if filament_delta_n is not None:
    if (
        not np.isfinite(filament_delta_n)
        or filament_delta_n <= 0.0
    ):
        raise ValueError(
            "filament_delta_n must be positive and finite."
        )

if not xi_sigma < filament_length:
    raise ValueError(
        "The frozen geometry requires "
        "xi_sigma < filament_length."
    )
if not xi_sigma < filament_width:
    raise ValueError(
        "The frozen geometry requires "
        "xi_sigma < filament_width."
    )

filament_x1 = np.float64(
    filament_center_x - 0.5 * filament_length
)
filament_x2 = np.float64(
    filament_center_x + 0.5 * filament_length
)
filament_y1 = np.float64(
    filament_center_y - 0.5 * filament_width
)
filament_y2 = np.float64(
    filament_center_y + 0.5 * filament_width
)

if not (xmin < filament_x1 < filament_x2 < xmax):
    raise ValueError(
        "The nominal filament ends must lie inside "
        "the x boundaries."
    )
if not (ymin < filament_y1 < filament_y2 < ymax):
    raise ValueError(
        "The nominal filament sides must lie inside "
        "the y boundaries."
    )


# =====================================================================
# Double-tanh boundary-tail audit
# =====================================================================
def _normalised_double_tanh(
    coordinate,
    lower,
    upper,
    transition_scale,
):
    """Return a finite double-tanh window normalised at its centre."""
    coordinate = np.asarray(
        coordinate,
        dtype=float,
    )
    lower = float(lower)
    upper = float(upper)
    transition_scale = float(transition_scale)

    if not lower < upper:
        raise ValueError(
            "A double-tanh window requires lower < upper."
        )
    if (
        transition_scale <= 0.0
        or not np.isfinite(transition_scale)
    ):
        raise ValueError(
            "transition_scale must be positive and finite."
        )

    denominator = (
        2.0
        * np.tanh(
            (upper - lower)
            / (2.0 * transition_scale)
        )
    )

    if denominator <= 0.0 or not np.isfinite(denominator):
        raise ValueError(
            "Invalid double-tanh normalisation denominator."
        )

    return (
        np.tanh(
            (coordinate - lower)
            / transition_scale
        )
        - np.tanh(
            (coordinate - upper)
            / transition_scale
        )
    ) / denominator


if filament_active:
    _west_east_tail = max(
        float(
            _normalised_double_tanh(
                xmin,
                filament_x1,
                filament_x2,
                filament_delta_s,
            )
        ),
        float(
            _normalised_double_tanh(
                xmax,
                filament_x1,
                filament_x2,
                filament_delta_s,
            )
        ),
    )

    _south_north_tail = max(
        float(
            _normalised_double_tanh(
                ymin,
                filament_y1,
                filament_y2,
                filament_delta_n,
            )
        ),
        float(
            _normalised_double_tanh(
                ymax,
                filament_y1,
                filament_y2,
                filament_delta_n,
            )
        ),
    )

    boundary_tail_max = np.float64(
        max(
            _west_east_tail,
            _south_north_tail,
        )
    )
else:
    boundary_tail_max = np.float64(0.0)

boundary_theta_rho_departure = np.float64(
    delta_theta_rho * boundary_tail_max
)

if boundary_tail_max > tau_tail:
    raise ValueError(
        "The selected filament fails the geometric-boundary "
        "tail test: "
        f"max boundary mask={boundary_tail_max:.8e} > "
        f"tau_tail={tau_tail:.8e}."
    )


# =====================================================================
# Fixed connected thermal trace
# =====================================================================
C_theta = np.float64(
    theta_rho_ref / Fr**2
)
C_gamma = np.float64(
    np.sqrt(C_theta)
)

if not np.isclose(
    C_gamma**2,
    C_theta,
    rtol=0.0,
    atol=1.0e-14,
):
    raise ValueError(
        "C_gamma and C_theta are inconsistent."
    )


# =====================================================================
# Misalignment diagnostic tolerances
# =====================================================================
diagnostic_gradient_relative_tolerance = np.float64(
    1.0e-10
)
diagnostic_gradient_absolute_tolerance = np.float64(
    1.0e-14
)


# =====================================================================
# Output identity and paths
# =====================================================================
def _float_token(value):
    """Return a compact filesystem-safe token for a finite float."""
    value = float(value)

    if not np.isfinite(value):
        raise ValueError(
            "Output tokens require finite values."
        )

    return (
        format(value, ".12g")
        .replace("-", "m")
        .replace(".", "p")
    )


if nx == ny:
    _grid_token = f"nx{nx}"
else:
    _grid_token = f"nx{nx}_ny{ny}"

numerical_variant = (
    f"{_grid_token}_"
    f"dt{_float_token(dt)}_"
    f"save{save_every:03d}"
)

output_root = Path("experiments")
output_dir = (
    output_root
    / case_id
    / numerical_variant
)
output_file = (
    output_dir
    / f"trsw_{case_id}.nc"
)
metadata_file = (
    output_dir
    / "run_metadata.txt"
)
log_file = (
    output_dir
    / "run.log"
)

# Compatibility alias expected by saver/main.
fname = str(output_file)


# =====================================================================
# Retained prognostic histories
# =====================================================================
# The regenerated RK4/main modules will advance a rolling current state
# through n_steps and copy into these arrays at save_every intervals.
u = np.empty(
    (nx + 1, ny, n_saved_records),
    dtype=float,
)
v = np.empty(
    (nx, ny + 1, n_saved_records),
    dtype=float,
)
xi = np.empty(
    (nx, ny, n_saved_records),
    dtype=float,
)
gamma = np.empty(
    (nx, ny, n_saved_records),
    dtype=float,
)


# =====================================================================
# Temporary aliases for the immediately preceding initializer interface
# =====================================================================
# The regenerated initializer will use delta_theta_rho and the finite
# filament parameters directly. This alias only prevents import failure
# while files are regenerated one at a time.
theta_rho_amplitude = np.float64(
    -delta_theta_rho
    if filament_active
    else 0.0
)

L_f = filament_length
W_f = filament_width
delta_s = filament_delta_s
delta_n = filament_delta_n


# =====================================================================
# Human-readable run summary
# =====================================================================
def run_summary():
    """Return selected, derived, and output settings."""
    return {
        "case_id": case_id,
        "surface_mode": surface_mode,
        "buoyancy_mode": buoyancy_mode,
        "xi_amplitude": float(xi_amplitude),
        "xi_sigma": float(xi_sigma),
        "filament_active": bool(filament_active),
        "filament_delta_n": (
            None
            if filament_delta_n is None
            else float(filament_delta_n)
        ),
        "theta_rho_warm": float(theta_rho_warm),
        "theta_rho_cold": float(theta_rho_cold),
        "delta_theta_rho": float(delta_theta_rho),
        "rho_warm": float(rho_warm),
        "rho_cold": float(rho_cold),
        "nx": int(nx),
        "ny": int(ny),
        "dt": float(dt),
        "t_end": float(t_end),
        "n_steps": int(n_steps),
        "save_every": int(save_every),
        "dt_save": float(dt_save),
        "n_saved_records": int(n_saved_records),
        "boundary_tail_max": float(boundary_tail_max),
        "tau_tail": float(tau_tail),
        "numerical_variant": numerical_variant,
        "output_file": str(output_file),
        "overwrite": bool(overwrite),
    }