"""Periodic C-grid solver for the minimal depth-independent Ripa/TRSW system.

Physical variables
------------------
eta   : free-surface displacement at cell centres
u, v  : face-normal velocities on east and north cell faces
chi   : conservative thermal content h*theta at cell centres
theta : diagnostic dimensionless buoyancy (rho_ref-rho)/rho_ref
h     : H0 + eta - bottom

The model is doubly periodic and advances (eta, u, v, chi) with SSP-RK2.
Advection uses MUSCL reconstruction with a Van Leer limiter. Pressure gradients
are centred. Bottom topography is static and configurable; validated baseline
experiments use a flat bottom.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class GridConvention:
    eta: str = "cell centre"
    theta: str = "cell centre"
    chi: str = "cell centre"
    bottom: str = "cell centre"
    u: str = "east face of cell (i,j)"
    v: str = "north face of cell (i,j)"
    zeta: str = "northeast corner of cell (i,j)"


class ThermalShallowWater2D:
    """Minimal periodic thermal rotating shallow-water model.

    The implementation is the depth-independent Ripa/TRSW system, not the
    vertically linear thermodynamic extension of Ripa (1995).
    """

    def __init__(
        self,
        nx: int = 128,
        ny: int = 128,
        lx: float = 100.0,
        ly: float = 100.0,
        H0: float = 10.0,
        g: float = 9.8065,
        rho_ref: float = 1025.0,
        f0: float = 1.0,
        cfl: float = 0.30,
        h_min: float = 1.0e-8,
        theta_min: float = 1.0e-12,
        max_step_retries: int = 8,
        alignment_threshold: float = 1.0e-8,
    ) -> None:
        if nx < 4 or ny < 4:
            raise ValueError("nx and ny must each be at least 4")
        if lx <= 0 or ly <= 0 or H0 <= 0 or g <= 0 or rho_ref <= 0:
            raise ValueError("Domain sizes, H0, g, and rho_ref must be positive")
        if not 0 < cfl <= 0.5:
            raise ValueError("Use 0 < cfl <= 0.5 for SSP-RK2")

        self.nx, self.ny = int(nx), int(ny)
        self.lx, self.ly = float(lx), float(ly)
        self.dx, self.dy = self.lx / self.nx, self.ly / self.ny
        self.H0, self.g = float(H0), float(g)
        self.rho_ref, self.f0 = float(rho_ref), float(f0)
        self.cfl = float(cfl)
        self.h_min, self.theta_min = float(h_min), float(theta_min)
        self.max_step_retries = int(max_step_retries)
        self.alignment_threshold = float(alignment_threshold)
        self.grid = GridConvention()

        xc = (np.arange(self.nx) + 0.5) * self.dx
        yc = (np.arange(self.ny) + 0.5) * self.dy
        self.X, self.Y = np.meshgrid(xc, yc, indexing="ij")

        shape = (self.nx, self.ny)
        self.bottom = np.zeros(shape, dtype=np.float64)
        self.eta = np.zeros(shape, dtype=np.float64)
        self.u = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)

        theta0 = np.full(shape, 1.0e-3, dtype=np.float64)
        self.chi = self.H0 * theta0
        self.time = 0.0
        self.step_count = 0
        self.history: dict[str, list[float]] = {}
        self._initial_pe: Optional[float] = None
        self._initial_integrals: Optional[dict[str, float]] = None
        self._reset_history()
        self._validate_state(self.eta, self.u, self.v, self.chi, "initial state")

    # ---------- basic geometry and thermodynamics ----------
    def thickness(self, eta: Optional[np.ndarray] = None) -> np.ndarray:
        eta = self.eta if eta is None else eta
        return self.H0 + eta - self.bottom

    def theta(
        self, eta: Optional[np.ndarray] = None, chi: Optional[np.ndarray] = None
    ) -> np.ndarray:
        eta = self.eta if eta is None else eta
        chi = self.chi if chi is None else chi
        return chi / self.thickness(eta)

    def density(self) -> np.ndarray:
        return self.rho_ref * (1.0 - self.theta())

    def reduced_gravity(self) -> np.ndarray:
        return self.g * self.theta()

    def set_bottom_topography(self, bottom: np.ndarray) -> None:
        bottom = self._validated_array(bottom, "bottom")
        previous = self.bottom.copy()
        self.bottom[...] = bottom
        try:
            self._validate_state(self.eta, self.u, self.v, self.chi, "topography update")
        except Exception:
            self.bottom[...] = previous
            raise

    def set_initial_fields(
        self,
        eta_init: np.ndarray,
        theta_init: Optional[np.ndarray] = None,
        rho_init: Optional[np.ndarray] = None,
        u_init: Optional[np.ndarray] = None,
        v_init: Optional[np.ndarray] = None,
    ) -> None:
        if (theta_init is None) == (rho_init is None):
            raise ValueError("Provide exactly one of theta_init or rho_init")
        eta = self._validated_array(eta_init, "eta_init")
        if theta_init is not None:
            theta = self._validated_array(theta_init, "theta_init")
        else:
            rho = self._validated_array(rho_init, "rho_init")
            theta = (self.rho_ref - rho) / self.rho_ref

        u = np.zeros_like(eta) if u_init is None else self._validated_array(u_init, "u_init")
        v = np.zeros_like(eta) if v_init is None else self._validated_array(v_init, "v_init")
        h = self.H0 + eta - self.bottom
        chi = h * theta
        self._validate_state(eta, u, v, chi, "set_initial_fields")

        self.eta[...] = eta
        self.u[...] = u
        self.v[...] = v
        self.chi[...] = chi
        self.time = 0.0
        self.step_count = 0
        self._initial_pe = None
        self._initial_integrals = None
        self._reset_history()

    def _validated_array(self, array: np.ndarray, name: str) -> np.ndarray:
        out = np.asarray(array, dtype=np.float64)
        if out.shape != (self.nx, self.ny):
            raise ValueError(f"{name} must have shape {(self.nx, self.ny)}, got {out.shape}")
        if not np.all(np.isfinite(out)):
            raise ValueError(f"{name} contains non-finite values")
        return out

    def _validate_state(self, eta, u, v, chi, label: str) -> None:
        for name, q in (("eta", eta), ("u", u), ("v", v), ("chi", chi)):
            if q.shape != (self.nx, self.ny) or not np.all(np.isfinite(q)):
                raise FloatingPointError(f"Invalid {name} at {label}")
        h = self.H0 + eta - self.bottom
        if np.min(h) <= self.h_min:
            raise FloatingPointError(f"Non-positive thickness at {label}: min(h)={np.min(h):.6e}")
        theta = chi / h
        if np.min(theta) <= self.theta_min or np.max(theta) >= 1.0:
            raise FloatingPointError(
                f"Buoyancy outside ({self.theta_min},1) at {label}: "
                f"range=({np.min(theta):.6e},{np.max(theta):.6e})"
            )

    # ---------- periodic C-grid interpolation ----------
    @staticmethod
    def _roll(q, shift, axis):
        return np.roll(q, shift, axis=axis)

    def center_to_u(self, q):
        return 0.5 * (q + self._roll(q, -1, 0))

    def center_to_v(self, q):
        return 0.5 * (q + self._roll(q, -1, 1))

    def u_to_center(self, u):
        return 0.5 * (u + self._roll(u, 1, 0))

    def v_to_center(self, v):
        return 0.5 * (v + self._roll(v, 1, 1))

    def v_to_u(self, v):
        return 0.25 * (
            v + self._roll(v, -1, 0) + self._roll(v, 1, 1) + self._roll(self._roll(v, -1, 0), 1, 1)
        )

    def u_to_v(self, u):
        return 0.25 * (
            u + self._roll(u, 1, 0) + self._roll(u, -1, 1) + self._roll(self._roll(u, 1, 0), -1, 1)
        )

    # ---------- Van Leer MUSCL operators ----------
    @staticmethod
    def van_leer_slope(dm, dp):
        same_sign = dm * dp > 0.0
        denom = dm + dp
        slope = np.zeros_like(dm)
        safe = same_sign & (np.abs(denom) > np.finfo(float).eps)
        slope[safe] = 2.0 * dm[safe] * dp[safe] / denom[safe]
        return slope

    def reconstruct(self, q, axis):
        dm = q - self._roll(q, 1, axis)
        dp = self._roll(q, -1, axis) - q
        slope = self.van_leer_slope(dm, dp)
        left = q + 0.5 * slope
        right = self._roll(q, -1, axis) - 0.5 * self._roll(slope, -1, axis)
        return left, right

    def scalar_flux(self, q, face_velocity, axis):
        left, right = self.reconstruct(q, axis)
        return face_velocity * np.where(face_velocity >= 0.0, left, right)

    def conservative_divergence(self, fx, fy):
        return (fx - self._roll(fx, 1, 0)) / self.dx + (fy - self._roll(fy, 1, 1)) / self.dy

    def advective_term(self, q, ax_face, ay_face):
        """MUSCL approximation of ax*q_x + ay*q_y on q's own grid."""
        fx = self.scalar_flux(q, ax_face, 0)
        fy = self.scalar_flux(q, ay_face, 1)
        div_aq = self.conservative_divergence(fx, fy)
        div_a = (ax_face - self._roll(ax_face, 1, 0)) / self.dx + (
            ay_face - self._roll(ay_face, 1, 1)
        ) / self.dy
        return div_aq - q * div_a

    # ---------- RHS and time integration ----------
    def _rhs(self, eta, u, v, chi):
        self._validate_state(eta, u, v, chi, "RHS")
        h = self.H0 + eta - self.bottom
        theta = chi / h

        # Conservative mass and thermal-content fluxes.
        hfx = self.scalar_flux(h, u, 0)
        hfy = self.scalar_flux(h, v, 1)
        chifx = self.scalar_flux(chi, u, 0)
        chify = self.scalar_flux(chi, v, 1)
        eta_t = -self.conservative_divergence(hfx, hfy)
        chi_t = -self.conservative_divergence(chifx, chify)

        # C-grid advective velocities at the u and v locations.
        v_u = self.v_to_u(v)
        u_v = self.u_to_v(u)
        u_x_interface = 0.5 * (u + self._roll(u, -1, 0))
        v_u_y_interface = 0.5 * (v_u + self._roll(v_u, -1, 1))
        u_v_x_interface = 0.5 * (u_v + self._roll(u_v, -1, 0))
        v_y_interface = 0.5 * (v + self._roll(v, -1, 1))
        adv_u = self.advective_term(u, u_x_interface, v_u_y_interface)
        adv_v = self.advective_term(v, u_v_x_interface, v_y_interface)

        # Centred thermal pressure force at the appropriate faces.
        theta_u = self.center_to_u(theta)
        theta_v = self.center_to_v(theta)
        h_u = self.center_to_u(h)
        h_v = self.center_to_v(h)
        deta_dx_u = (self._roll(eta, -1, 0) - eta) / self.dx
        deta_dy_v = (self._roll(eta, -1, 1) - eta) / self.dy
        dtheta_dx_u = (self._roll(theta, -1, 0) - theta) / self.dx
        dtheta_dy_v = (self._roll(theta, -1, 1) - theta) / self.dy
        pressure_u = self.g * theta_u * deta_dx_u + 0.5 * self.g * h_u * dtheta_dx_u
        pressure_v = self.g * theta_v * deta_dy_v + 0.5 * self.g * h_v * dtheta_dy_v

        u_t = -adv_u + self.f0 * v_u - pressure_u
        v_t = -adv_v - self.f0 * u_v - pressure_v
        return eta_t, u_t, v_t, chi_t

    def compute_dt(self, eta=None, u=None, v=None, chi=None):
        eta = self.eta if eta is None else eta
        u = self.u if u is None else u
        v = self.v if v is None else v
        chi = self.chi if chi is None else chi
        self._validate_state(eta, u, v, chi, "CFL")
        h = self.H0 + eta - self.bottom
        theta = chi / h
        c = np.sqrt(self.g * theta * h)
        cu = self.center_to_u(c)
        cv = self.center_to_v(c)
        sx = float(np.max(np.abs(u) + cu))
        sy = float(np.max(np.abs(v) + cv))
        denom = sx / self.dx + sy / self.dy
        if not np.isfinite(denom) or denom <= 0.0:
            raise FloatingPointError("Invalid CFL wave/advection speed")
        return self.cfl / denom

    def step_ssp_rk2(self, dt=None):
        dt_try = self.compute_dt() if dt is None else float(dt)
        q0 = tuple(q.copy() for q in (self.eta, self.u, self.v, self.chi))

        for _ in range(self.max_step_retries + 1):
            try:
                k1 = self._rhs(*q0)
                q1 = tuple(q + dt_try * k for q, k in zip(q0, k1))
                self._validate_state(*q1, "SSP-RK2 stage 1")
                k2 = self._rhs(*q1)
                q2 = tuple(0.5 * q + 0.5 * (s + dt_try * k) for q, s, k in zip(q0, q1, k2))
                self._validate_state(*q2, "SSP-RK2 stage 2")
                self.eta[:], self.u[:], self.v[:], self.chi[:] = q2
                self.time += dt_try
                self.step_count += 1
                return dt_try
            except FloatingPointError:
                dt_try *= 0.5
        raise FloatingPointError("SSP-RK2 step failed after maximum retries")

    # ---------- diagnostics ----------
    def relative_vorticity(self):
        return (self._roll(self.v, -1, 0) - self.v) / self.dx - (
            self._roll(self.u, -1, 1) - self.u
        ) / self.dy

    def corner_average(self, q):
        return 0.25 * (q + self._roll(q, -1, 0) + self._roll(q, -1, 1) + self._roll(self._roll(q, -1, 0), -1, 1))

    def center_gradient(self, q):
        qx = (self._roll(q, -1, 0) - self._roll(q, 1, 0)) / (2.0 * self.dx)
        qy = (self._roll(q, -1, 1) - self._roll(q, 1, 1)) / (2.0 * self.dy)
        return qx, qy

    def compute_diagnostics(self):
        self._validate_state(self.eta, self.u, self.v, self.chi, "diagnostics")
        h = self.thickness()
        theta = self.theta()
        rho = self.density()
        zeta = self.relative_vorticity()
        h_corner = self.corner_average(h)
        thickness_pv = (self.f0 + zeta) / h_corner

        uc, vc = self.u_to_center(self.u), self.v_to_center(self.v)
        area = self.dx * self.dy
        kinetic_energy = float(np.sum(0.5 * h * (uc**2 + vc**2)) * area)
        pe_density = 0.5 * self.g * theta * h**2 + self.g * h * theta * self.bottom
        potential_energy = float(np.sum(pe_density) * area)
        if self._initial_pe is None:
            self._initial_pe = potential_energy

        hx, hy = self.center_gradient(h)
        tx, ty = self.center_gradient(theta)
        jacobian = hx * ty - hy * tx
        pv_baroclinic_source = 0.5 * self.g * jacobian / h
        grad_product = np.hypot(hx, hy) * np.hypot(tx, ty)
        max_grad_product = float(np.max(grad_product))
        threshold = self.alignment_threshold * max_grad_product
        valid = grad_product > threshold if max_grad_product > 0.0 else np.zeros_like(grad_product, dtype=bool)
        cos_alpha = np.full_like(h, np.nan)
        sin_alpha = np.full_like(h, np.nan)
        cos_alpha[valid] = (hx[valid] * tx[valid] + hy[valid] * ty[valid]) / grad_product[valid]
        sin_alpha[valid] = jacobian[valid] / grad_product[valid]
        weights = np.where(valid, grad_product, 0.0)
        weight_sum = float(np.sum(weights))
        weighted_abs_sin = float(np.nansum(weights * np.abs(sin_alpha)) / weight_sum) if weight_sum else np.nan
        weighted_cos = float(np.nansum(weights * cos_alpha) / weight_sum) if weight_sum else np.nan

        mass = float(np.sum(h) * area)
        thermal_content = float(np.sum(self.chi) * area)
        total_energy = kinetic_energy + potential_energy
        if self._initial_integrals is None:
            self._initial_integrals = {
                "mass": mass,
                "thermal_content": thermal_content,
                "total_energy": total_energy,
            }

        return {
            "h": h,
            "theta": theta,
            "density": rho,
            "zeta": zeta,
            "thickness_pv": thickness_pv,
            "jacobian_h_theta": jacobian,
            "pv_baroclinic_source": pv_baroclinic_source,
            "cos_alpha": cos_alpha,
            "sin_alpha": sin_alpha,
            "valid_alignment_fraction": float(np.mean(valid)),
            "weighted_abs_sin_alpha": weighted_abs_sin,
            "weighted_cos_alpha": weighted_cos,
            "rms_zeta": float(np.sqrt(np.mean(zeta**2))),
            "rms_jacobian": float(np.sqrt(np.mean(jacobian**2))),
            "rms_pv_baroclinic_source": float(np.sqrt(np.mean(pv_baroclinic_source**2))),
            "max_abs_jacobian": float(np.max(np.abs(jacobian))),
            "kinetic_energy": kinetic_energy,
            "potential_energy": potential_energy,
            "potential_energy_anomaly": potential_energy - self._initial_pe,
            "total_energy": total_energy,
            "mass": mass,
            "thermal_content": thermal_content,
            "mass_relative_drift": self._relative_drift(mass, "mass"),
            "thermal_content_relative_drift": self._relative_drift(thermal_content, "thermal_content"),
            "energy_relative_drift": self._relative_drift(total_energy, "total_energy"),
        }

    def _relative_drift(self, value, key):
        if self._initial_integrals is None:
            return 0.0
        reference = self._initial_integrals[key]
        return (value - reference) / reference if reference != 0.0 else value - reference

    def _reset_history(self):
        keys = (
            "time", "kinetic_energy", "potential_energy", "potential_energy_anomaly",
            "total_energy", "mass_relative_drift", "thermal_content_relative_drift",
            "energy_relative_drift", "rms_zeta", "rms_jacobian", "rms_pv_baroclinic_source",
            "weighted_abs_sin_alpha", "weighted_cos_alpha", "valid_alignment_fraction",
        )
        self.history = {key: [] for key in keys}

    def record_diagnostics(self):
        d = self.compute_diagnostics()
        for key in self.history:
            self.history[key].append(self.time if key == "time" else float(d[key]))
        return d

    def run(self, t_end=15.0, diag_interval=25, log_interval=100):
        if t_end < self.time:
            raise ValueError("t_end must not precede the current model time")
        self.record_diagnostics()
        while self.time < t_end:
            dt = min(self.compute_dt(), t_end - self.time)
            self.step_ssp_rk2(dt)
            if self.step_count % diag_interval == 0 or self.time >= t_end:
                d = self.record_diagnostics()
                if self.step_count % log_interval == 0 or self.time >= t_end:
                    print(
                        f"step={self.step_count:6d} t={self.time:10.5f} "
                        f"KE={d['kinetic_energy']:.6e} "
                        f"PEanom={d['potential_energy_anomaly']:.6e} "
                        f"RMS(zeta)={d['rms_zeta']:.6e} "
                        f"<|sin(alpha)|>={d['weighted_abs_sin_alpha']:.4f}"
                    )
        return self.history


def periodic_mode(X, Y, amplitude, kx_mode, ky_mode, lx, ly, phase=0.0):
    """Construct a guaranteed periodic cosine mode on the model cell centres."""
    argument = 2.0 * np.pi * (kx_mode * X / lx + ky_mode * Y / ly) + phase
    return amplitude * np.cos(argument)


if __name__ == "__main__":
    model = ThermalShallowWater2D(nx=128, ny=128, H0=10.0, cfl=0.30)
    eta0 = periodic_mode(model.X, model.Y, 0.30, 1, 0, model.lx, model.ly)
    theta0 = 1.0e-3 + periodic_mode(model.X, model.Y, 8.0e-5, 0, 1, model.lx, model.ly)
    model.set_initial_fields(eta_init=eta0, theta_init=theta0)
    model.run(t_end=15.0, diag_interval=25, log_interval=100)
