import matplotlib.pyplot as plt
import numpy as np


class ThermalShallowWater2D:

    def __init__(self, nx=128, ny=128, lx=100.0, ly=100.0, f0=1.0, cfl=0.4):
        self.nx = nx
        self.ny = ny
        self.dx = lx / nx
        self.dy = ly / ny
        self.f = f0  # Coriolis parameter
        self.cfl = cfl  # Courant number (<= 0.5 for SSP-RK2)

        # Cell-center coordinates (for eta, Theta, b, h)
        x_c = (np.arange(nx) + 0.5) * self.dx
        y_c = (np.arange(ny) + 0.5) * self.dy
        self.X, self.Y = np.meshgrid(x_c, y_c, indexing="ij")

        # Static bottom topography b(x, y) at cell centers
        self.b = np.zeros((nx, ny))

        # Prognostic state variables: Q = [eta, u, v, Theta]
        self.eta = np.zeros((nx, ny))  # Free-surface elevation at (i, j)
        self.u = np.zeros((nx, ny))  # x-velocity at east face (i+1/2, j)
        self.v = np.zeros((nx, ny))  # y-velocity at north face (i, j+1/2)
        self.Theta = np.ones((nx, ny))  # Buoyancy / potential temp at (i, j)

    def initialize_thermal_vortex(self):
        """Sets up a warm-core geostrophically balanced thermal vortex."""
        x0, y0 = 0.5 * self.nx * self.dx, 0.5 * self.ny * self.dy
        r2 = (self.X - x0) ** 2 + (self.Y - y0) ** 2
        R = 12.0

        # Background depth = 10.0, warm temperature anomaly in center
        self.eta = 10.0 - 0.25 * np.exp(-r2 / R**2)
        self.Theta = 9.81 * (1.0 + 0.08 * np.exp(-r2 / R**2))

        # Initialize geostrophic velocity balance on C-grid faces
        # u at (i+1/2, j), v at (i, j+1/2)
        eta_at_u = 0.5 * (self.eta + np.roll(self.eta, -1, axis=0))
        deta_dy_at_u = (
            np.roll(eta_at_u, -1, axis=1) - np.roll(eta_at_u, 1, axis=1)
        ) / (2.0 * self.dy)
        Th_at_u = 0.5 * (self.Theta + np.roll(self.Theta, -1, axis=0))
        dTh_dy_at_u = (
            np.roll(Th_at_u, -1, axis=1) - np.roll(Th_at_u, 1, axis=1)
        ) / (2.0 * self.dy)
        h_at_u = eta_at_u - 0.5 * (self.b + np.roll(self.b, -1, axis=0))

        eta_at_v = 0.5 * (self.eta + np.roll(self.eta, -1, axis=1))
        deta_dx_at_v = (
            np.roll(eta_at_v, -1, axis=0) - np.roll(eta_at_v, 1, axis=0)
        ) / (2.0 * self.dx)
        Th_at_v = 0.5 * (self.Theta + np.roll(self.Theta, -1, axis=1))
        dTh_dx_at_v = (
            np.roll(Th_at_v, -1, axis=0) - np.roll(Th_at_v, 1, axis=0)
        ) / (2.0 * self.dx)
        h_at_v = eta_at_v - 0.5 * (self.b + np.roll(self.b, -1, axis=1))

        # Thermal geostrophic balance: f * u = -(Theta * deta/dy + 0.5 * h * dTheta/dy)
        self.u = -(Th_at_u * deta_dy_at_u + 0.5 * h_at_u * dTh_dy_at_u) / self.f
        self.v = (Th_at_v * deta_dx_at_v + 0.5 * h_at_v * dTh_dx_at_v) / self.f

    def compute_diagnostics(self, eta, u, v, Theta):
        """Computes diagnostic quantities: h, c, hu, hv, P, and potential vorticity q."""
        # 1. Layer thickness at cell center
        h = np.maximum(eta - self.b, 1e-6)

        # 2. Gravity wave speed at cell center
        c = np.sqrt(Theta * h)

        # 3. Interpolate thickness onto cell faces
        h_u = 0.5 * (h + np.roll(h, -1, axis=0))
        h_v = 0.5 * (h + np.roll(h, -1, axis=1))

        # 4. Mass fluxes on faces (i+1/2, j) and (i, j+1/2)
        hu = h_u * u
        hv = h_v * v

        # 5. Depth-integrated hydrostatic pressure
        P = 0.5 * Theta * (h**2)

        # 6. Potential vorticity q = (dv/dx - du/dy + f) / h at cell corners (i+1/2, j+1/2)
        dv_dx = (np.roll(v, -1, axis=0) - v) / self.dx
        du_dy = (np.roll(u, -1, axis=1) - u) / self.dy
        h_corner = 0.25 * (
            h
            + np.roll(h, -1, axis=0)
            + np.roll(h, -1, axis=1)
            + np.roll(np.roll(h, -1, axis=0), -1, axis=1)
        )
        q = (dv_dx - du_dy + self.f) / h_corner

        return {"h": h, "c": c, "hu": hu, "hv": hv, "P": P, "q": q}

    def compute_dt(self, u, v, c):
        """Computes adaptive time step from CFL stability criterion."""
        max_sx = np.max(np.abs(u) + c)
        max_sy = np.max(np.abs(v) + c)
        dt_x = self.dx / max(max_sx, 1e-8)
        dt_y = self.dy / max(max_sy, 1e-8)
        return self.cfl * min(dt_x, dt_y)

    @staticmethod
    def _upwind_dx(field, vel_x, dx):
        """1st-order upwind x-derivative."""
        df_back = (field - np.roll(field, 1, axis=0)) / dx
        df_forw = (np.roll(field, -1, axis=0) - field) / dx
        return np.maximum(vel_x, 0.0) * df_back + np.minimum(vel_x, 0.0) * df_forw

    @staticmethod
    def _upwind_dy(field, vel_y, dy):
        """1st-order upwind y-derivative."""
        df_back = (field - np.roll(field, 1, axis=1)) / dy
        df_forw = (np.roll(field, -1, axis=1) - field) / dy
        return np.maximum(vel_y, 0.0) * df_back + np.minimum(vel_y, 0.0) * df_forw

    def spatial_tendencies(self, eta, u, v, Theta):
        """Evaluates L(Q) = [d_eta/dt, du/dt, dv/dt, d_Theta/dt]."""
        diag = self.compute_diagnostics(eta, u, v, Theta)
        h, hu, hv = diag["h"], diag["hu"], diag["hv"]

        # 1. Free-surface tendency at cell center (i, j)
        d_hu_dx = (hu - np.roll(hu, 1, axis=0)) / self.dx
        d_hv_dy = (hv - np.roll(hv, 1, axis=1)) / self.dy
        d_eta_dt = -(d_hu_dx + d_hv_dy)

        # 2. Thermal tendency at cell center (i, j)
        u_c = 0.5 * (u + np.roll(u, 1, axis=0))
        v_c = 0.5 * (v + np.roll(v, 1, axis=1))
        d_Theta_dt = -(
            self._upwind_dx(Theta, u_c, self.dx)
            + self._upwind_dy(Theta, v_c, self.dy)
        )

        # 3. X-momentum tendency at east face (i+1/2, j)
        Th_face_x = 0.5 * (Theta + np.roll(Theta, -1, axis=0))
        h_face_x = 0.5 * (h + np.roll(h, -1, axis=0))
        pgf_x = -Th_face_x * (
            (np.roll(eta, -1, axis=0) - eta) / self.dx
        ) - 0.5 * h_face_x * ((np.roll(Theta, -1, axis=0) - Theta) / self.dx)

        v_at_u = 0.25 * (
            v
            + np.roll(v, 1, axis=1)
            + np.roll(v, -1, axis=0)
            + np.roll(np.roll(v, -1, axis=0), 1, axis=1)
        )
        cor_x = self.f * v_at_u
        adv_x = self._upwind_dx(u, u, self.dx) + self._upwind_dy(
            u, v_at_u, self.dy
        )
        d_u_dt = -adv_x + cor_x + pgf_x

        # 4. Y-momentum tendency at north face (i, j+1/2)
        Th_face_y = 0.5 * (Theta + np.roll(Theta, -1, axis=1))
        h_face_y = 0.5 * (h + np.roll(h, -1, axis=1))
        pgf_y = -Th_face_y * (
            (np.roll(eta, -1, axis=1) - eta) / self.dy
        ) - 0.5 * h_face_y * ((np.roll(Theta, -1, axis=1) - Theta) / self.dy)

        u_at_v = 0.25 * (
            u
            + np.roll(u, 1, axis=0)
            + np.roll(u, -1, axis=1)
            + np.roll(np.roll(u, -1, axis=1), 1, axis=0)
        )
        cor_y = -self.f * u_at_v
        adv_y = self._upwind_dx(v, u_at_v, self.dx) + self._upwind_dy(
            v, v, self.dy
        )
        d_v_dt = -adv_y + cor_y + pgf_y

        return d_eta_dt, d_u_dt, d_v_dt, d_Theta_dt

    def step_ssp_rk2(self, dt):
        """Advances prognostic state [eta, u, v, Theta] by dt using SSP-RK2."""
        # Stage 1
        k1_eta, k1_u, k1_v, k1_Th = self.spatial_tendencies(
            self.eta, self.u, self.v, self.Theta
        )
        eta_1 = self.eta + dt * k1_eta
        u_1 = self.u + dt * k1_u
        v_1 = self.v + dt * k1_v
        Th_1 = self.Theta + dt * k1_Th

        # Stage 2
        k2_eta, k2_u, k2_v, k2_Th = self.spatial_tendencies(
            eta_1, u_1, v_1, Th_1
        )
        self.eta = 0.5 * (self.eta + eta_1 + dt * k2_eta)
        self.u = 0.5 * (self.u + u_1 + dt * k2_u)
        self.v = 0.5 * (self.v + v_1 + dt * k2_v)
        self.Theta = 0.5 * (self.Theta + Th_1 + dt * k2_Th)

    def run(self, t_end=15.0, log_interval=100):
        """Main time-marching execution loop."""
        t = 0.0
        step = 0
        while t < t_end:
            diag = self.compute_diagnostics(
                self.eta, self.u, self.v, self.Theta
            )
            dt = min(self.compute_dt(self.u, self.v, diag["c"]), t_end - t)

            self.step_ssp_rk2(dt)
            t += dt
            step += 1

            if step % log_interval == 0 or t >= t_end:
                mass = np.sum(diag["h"]) * self.dx * self.dy
                heat = np.sum(diag["h"] * self.Theta) * self.dx * self.dy
                print(
                    f"Step {step:4d} | t = {t:6.2f} | dt = {dt:.5f} | Mass = {mass:.4f} | Heat = {heat:.4f}"
                )

    def plot_state(self):
        """Plots free surface (eta), buoyancy (Theta), and potential vorticity (q)."""
        diag = self.compute_diagnostics(self.eta, self.u, self.v, self.Theta)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

        im0 = axes[0].pcolormesh(self.X, self.Y, self.eta, shading="auto")
        axes[0].set_title("Free Surface Elevation (η)")
        fig.colorbar(im0, ax=axes[0])

        im1 = axes[1].pcolormesh(
            self.X, self.Y, self.Theta, shading="auto", cmap="inferno"
        )
        axes[1].set_title("Buoyancy / Temperature (Θ)")
        fig.colorbar(im1, ax=axes[1])

        im2 = axes[2].pcolormesh(
            self.X, self.Y, diag["q"], shading="auto", cmap="RdBu_r"
        )
        axes[2].set_title("Potential Vorticity (q)")
        fig.colorbar(im2, ax=axes[2])

        for ax in axes:
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_aspect("equal")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    model = ThermalShallowWater2D(
        nx=128, ny=128, lx=100.0, ly=100.0, f0=1.0, cfl=0.4
    )
    model.initialize_thermal_vortex()
    model.run(t_end=50.0)
    model.plot_state()


