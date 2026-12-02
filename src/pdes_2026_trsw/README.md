README.md
# Solid-Wall Thermal Rotating Shallow-Water Model

This package implements the two-dimensional, single-layer Thermal Rotating
Shallow-Water (TRSW) model in a closed rectangular basin using a bounded
Arakawa C-grid and classical fourth-order Runge-Kutta time integration.

The implementation is the solid-wall counterpart of the periodic TRSW model.

---

## 1. Physical model

The prognostic variables are

- `u` — x-direction velocity,
- `v` — y-direction velocity,
- `xi` — free-surface displacement,
- `gamma` — square-root thermal/buoyancy variable.

The total layer thickness is

\[
D = D_{\rm ref} + \xi.
\]

The model buoyancy variable is

\[
\theta = \gamma^2.
\]

The physical relative-density contrast is

\[
\theta_\rho = {\rm Fr}^2\theta,
\]

so that

\[
\rho
=
\rho_{\rm ref}
\left(
1-\theta_\rho
\right).
\]

---

## 2. Solid-wall boundary conditions

The velocity boundary condition is impermeability:

\[
\hat{\mathbf n}\cdot\mathbf u=0.
\]

Therefore,

- `u = 0` on the west and east walls,
- `v = 0` on the south and north walls.

Tangential velocity is not forced to zero.

The thermal boundary condition is

\[
\hat{\mathbf n}\times\nabla\theta=0.
\]

A single connected fixed thermal boundary trace is used:

\[
\theta|_{\partial\Omega}=C_\theta,
\]

with

\[
C_\theta
=
\frac{\theta_{\rho,\rm ref}}{{\rm Fr}^2},
\]

and

\[
C_\gamma
=
\sqrt{C_\theta}.
\]

The prognostic `gamma` field is not projected to a boundary mean during
Runge-Kutta stages. Instead, the fixed geometric trace is supplied directly
to the boundary-aware numerical stencils.

This permits nonzero normal buoyancy gradients.

---

## 3. Bounded Arakawa C-grid

Scalar variables are stored at cell centres:

```text
xi, gamma, D, theta : (Nx, Ny)


The x velocity is stored on vertical faces:

u : (Nx+1, Ny)


including the west and east physical walls.

The y velocity is stored on horizontal faces:

v : (Nx, Ny+1)


including the south and north physical walls.

The scalar coordinates lie half a grid cell inside the physical walls.

No periodic wrapping is used.

4. Initial conditions

The model begins from rest:

u=v=0.u=v=0.

The original Gaussian free-surface perturbation is retained.

The wall-compatible thermal field is

θρ(x,y,0)=θρ,ref+Aρsin⁡(π(x−xmin⁡)Lx)sin⁡(π(y−ymin⁡)Ly).\theta_\rho(x,y,0) = \theta_{\rho,\rm ref} + A_\rho \sin\left( \frac{\pi(x-x_{\min})}{L_x} \right) \sin\left( \frac{\pi(y-y_{\min})}{L_y} \right).

Because the sine factors vanish on the geometric walls,

θρ∣∂Ω=θρ,ref.\theta_\rho|_{\partial\Omega} = \theta_{\rho,\rm ref}.
5. Numerical operators

solid_wall_operators.py provides the bounded-grid numerical operators.

These include:

scalar gradients,
fixed-trace scalar gradients,
scalar-to-face interpolation,
face-to-centre interpolation,
cross-velocity interpolation,
staggered velocity derivatives,
conservative flux divergence,
impermeability enforcement,
corner relative vorticity,
cell-centred relative vorticity,
signed thickness-buoyancy Jacobian,
gradient-misalignment angle,
PV source,
total vorticity,
potential vorticity,
material PV advection.

Interior derivatives use second-order centred differences.

Physical boundaries use second-order one-sided or fixed-trace closures.

No operator uses periodic np.roll wrapping.

6. Time integration

The solver uses classical four-stage RK4.

The wall-normal velocity condition is enforced before every RHS evaluation and again after the completed RK4 update.

The prognostic equations retain the TRSW structure of the periodic reference implementation.

The thickness equation is evaluated conservatively using face fluxes:

Dt+∇⋅(Du)=0.D_t+\nabla\cdot(D\mathbf u)=0.

Because the normal velocity vanishes on every physical wall, the normal thickness flux also vanishes there.

7. Diagnostics

The diagnostic definitions are

D=Dref+ξ,D=D_{\rm ref}+\xi, θ=γ2,\theta=\gamma^2, θρ=Fr2θ,\theta_\rho={\rm Fr}^2\theta, ρ=ρref(1−θρ).\rho = \rho_{\rm ref} (1-\theta_\rho).

Relative vorticity is

ζ=vx−uy.\zeta=v_x-u_y.

The total nondimensional vorticity is

ωa=f0+ϵζ.\omega_a = f_0+\epsilon\zeta.

Potential vorticity is

q=f0+ϵζD.q = \frac{f_0+\epsilon\zeta}{D}.

The signed thickness-buoyancy Jacobian is

J(D,θ)=Dxθy−Dyθx.J(D,\theta) = D_x\theta_y-D_y\theta_x.

The theoretical PV source is

Sq=J(D,θ)2D.S_q = \frac{J(D,\theta)}{2D}.

The diagnosed material PV tendency is

(DqDt)diag=qt+ucqx+vcqy.\left( \frac{Dq}{Dt} \right)_{\rm diag} = q_t + u_cq_x + v_cq_y.

The PV-budget residual is

Rq=(DqDt)diag−Sq.R_q = \left( \frac{Dq}{Dt} \right)_{\rm diag} - S_q.
8. Files

The implementation consists of:

parameters.py
initializer.py
solid_wall_operators.py
trsw_rk4.py
diagnostics.py
main.py
saver.py
visualise.py
test_diagnostics.py
test_solid_wall_operators.py
README.md

parameters.py

Defines:

physical parameters,
numerical parameters,
bounded-grid coordinates,
fixed thermal traces,
prognostic history arrays.
initializer.py

Constructs:

zero initial velocity,
Gaussian free-surface displacement,
wall-compatible thermal initial condition.
solid_wall_operators.py

Contains all bounded C-grid spatial operators.

trsw_rk4.py

Contains:

the semi-discrete TRSW RHS,
wall enforcement,
classical RK4 integration.
diagnostics.py

Contains the physical and numerical diagnostic calculations.

main.py

Initializes and integrates the model and then writes the output file.

saver.py

Writes prognostic and diagnostic fields to NetCDF.

visualise.py

Provides scalar, surface, velocity, forcing-response, PV-budget, and time-series visualisations.

test_diagnostics.py

Tests diagnostic definitions, RK-stage wall behaviour, and NetCDF output.

test_solid_wall_operators.py

Independent acceptance benchmark for the bounded numerical operators.

9. Python dependencies

Install the required packages with

python -m pip install numpy netCDF4 matplotlib pytest pillow


For MP4 animation output, Matplotlib also requires an available FFmpeg installation.

10. Run the tests

Run both default test modules with

pytest -q test_solid_wall_operators.py test_diagnostics.py


The independent operator benchmark can also be run explicitly with

SOLID_WALL_OPERATORS_MODULE=solid_wall_operators \
pytest -q test_solid_wall_operators.py


On Windows PowerShell, use

$env:SOLID_WALL_OPERATORS_MODULE="solid_wall_operators"
pytest -q test_solid_wall_operators.py

11. Run the model

Run

python main.py


The default output file is

trsw_cgrid_solid_wall.nc


During integration, the model prints diagnostic summaries including:

total layer mass,
minimum and maximum layer thickness,
maximum velocity component,
maximum wall-normal velocity error,
Jacobian RMS,
vorticity RMS,
maximum absolute vorticity.

The wall-normal velocity error should remain zero.

12. NetCDF structure

The prognostic variables are stored as

u(time, y, x_u)
v(time, y_v, x)
xi(time, y, x)
gamma(time, y, x)


Scalar-centred diagnostics are stored as

D(time, y, x)
theta(time, y, x)
theta_rho(time, y, x)
rho(time, y, x)
misalignment_angle(time, y, x)
signed_jacobian(time, y, x)
relative_vorticity(time, y, x)
total_vorticity(time, y, x)
potential_vorticity(time, y, x)
pv_source(time, y, x)
material_pv_tendency(time, y, x)
pv_budget_residual(time, y, x)


Scalar diagnostic time series include

signed_jacobian_rms
vorticity_rms
vorticity_max_abs
enstrophy
pv_source_rms
material_pv_tendency_rms
pv_budget_residual_rms

13. Visualisation
Free-surface surface animation
python visualise.py --mode surface --field xi

Scalar-field animation

For example,

python visualise.py \
    --mode scalar \
    --field relative_vorticity

Velocity magnitude
python visualise.py --mode speed


The staggered velocity is centred using adjacent bounded faces:

uc=ui−1/2,j+ui+1/2,j2,u_c = \frac{u_{i-1/2,j}+u_{i+1/2,j}}{2}, vc=vi,j−1/2+vi,j+1/22.v_c = \frac{v_{i,j-1/2}+v_{i,j+1/2}}{2}.

No periodic interpolation is used.

Thickness-buoyancy forcing response
python visualise.py --mode forcing


This displays

misalignment_angle
signed_jacobian
relative_vorticity
potential_vorticity

PV budget
python visualise.py --mode pvbudget


This displays

pv_source
material_pv_tendency
pv_budget_residual

Diagnostic time series
python visualise.py --mode timeseries

14. Save animations

Save a GIF with

python visualise.py \
    --mode forcing \
    --save forcing.gif


Save an MP4 with

python visualise.py \
    --mode pvbudget \
    --save pvbudget.mp4


Use

--stride N


to plot every Nth stored timestep.

The default is

--stride 1


so every stored timestep is included.

15. Validation scope

The default tests cover the bounded operator contract and diagnostic definitions.

They test:

second-order scalar derivatives,
second-order fixed-trace thermal derivatives,
absence of opposite-wall leakage,
exact impermeability,
interpolation consistency,
conservative wall fluxes,
bounded C-grid vorticity,
Jacobian sign,
PV-source formula,
epsilon-weighted PV,
material PV advection,
misalignment-angle behaviour,
RK-stage wall tendencies,
NetCDF dimensions,
diagnostic formula round trips.

Full model grid-convergence and timestep-convergence studies are intentionally reserved for a separate Phase-B validation stage.


