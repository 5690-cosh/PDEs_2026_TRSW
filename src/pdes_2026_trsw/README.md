# Solid-Wall Thermal Rotating Shallow-Water Model

This package implements the frozen **two-dimensional, single-layer, flat-bottom thermal rotating shallow-water (TRSW) model in a closed rectangular basin** using a bounded Arakawa C-grid.

The implementation follows the superseding solid-wall numerical-design specification. The periodic implementation was used only as a structural reference.

---

## 1. Model variables

The prognostic variables are

\[
(u,v,\xi,\gamma),
\]

with total active-layer thickness

\[
D = D_{\mathrm{ref}}+\xi.
\]

The thermal variables are diagnosed from

\[
\theta=\gamma^2,
\]

and

\[
\theta_\rho = Fr^2\theta.
\]

The diagnosed active-layer density is

\[
\rho
=
\rho_{\mathrm{ref}}
\left(1-\theta_\rho\right).
\]

Potential vorticity is

\[
q
=
\frac{f_0+\epsilon\zeta}{D},
\]

where

\[
\zeta=v_x-u_y.
\]

The theoretical TRSW PV source is

\[
\frac{J(D,\theta)}{2D},
\]

with

\[
J(D,\theta)
=
D_x\theta_y-D_y\theta_x.
\]

---

## 2. Numerical grid

The model uses a **bounded Arakawa C-grid**.

Scalar variables such as

- `xi`
- `gamma`
- `D`
- `theta`
- `q`

are stored at cell centres with shape

```text
(nx, ny)


The zonal velocity u is stored on vertical faces with shape

(nx + 1, ny)


and therefore explicitly includes the west and east physical walls.

The meridional velocity v is stored on horizontal faces with shape

(nx, ny + 1)


and explicitly includes the south and north physical walls.

Native relative vorticity is evaluated at geometric corners with shape

(nx + 1, ny + 1)


before being averaged to scalar centres.

No periodic wrapping is used.

3. Solid-wall boundary condition

The physical velocity boundary condition is impermeability:

n^⋅u=0.\widehat{\mathbf n}\cdot\mathbf u=0.

Therefore

u=0u=0

on the west and east walls, and

v=0v=0

on the south and north walls.

The corresponding wall-normal velocity tendencies are also exactly zero.

These constraints are imposed:

before every RK4 right-hand-side evaluation;
at every intermediate RK4 stage;
after the final RK4 combination.

Tangential velocity remains dynamically active.

The model therefore does not impose a no-slip condition.

A central interpretation of the implementation is

zero wall-normal velocity≠zero wall-normal force\boxed{ \text{zero wall-normal velocity} \neq \text{zero wall-normal force} }

and

zero wall-normal velocity≠zero wall-normal buoyancy gradient.\boxed{ \text{zero wall-normal velocity} \neq \text{zero wall-normal buoyancy gradient}. }

The solid wall supplies the reaction required to maintain impermeability.

4. Thermal boundary treatment

The model uses one fixed connected geometric thermal trace

C_theta


with

C_gamma = sqrt(C_theta)


and

Cγ2=Cθ.C_\gamma^2=C_\theta.

The trace is supplied only to wall-aware thermal derivative operators.

The cell-centred prognostic gamma field is not projected or overwritten at RK4 stages.

Consequently, the implementation permits nonzero physical wall-normal thermal gradients.

In particular,

∂nθ\partial_n\theta

is not forced to zero.

This is required because the scientific diagnostics depend on the interaction between

∇D\nabla D

and

∇θ.\nabla\theta.
5. Momentum discretization

The nonlinear momentum-advection terms retain the governing-equation form

uux+vuyuu_x+vu_y

and

uvx+vvy.uv_x+vv_y.

Only dynamically active momentum faces are evolved.

u_x

Second-order centred face-to-face differences are used at active u faces.

The exact wall value

u = 0


enters the stencil adjacent to the west and east walls.

u_y

Second-order centred differences are used internally.

Second-order one-sided differences are used at the first and last y rows.

v_y

Second-order centred face-to-face differences are used at active v faces.

The exact wall value

v = 0


enters the stencil adjacent to the south and north walls.

v_x

Second-order centred differences are used internally.

Second-order one-sided differences are used at the first and last x columns.

No opposite-wall data are used.

6. Cross-velocity interpolation and Coriolis terms

At dynamically active u faces, v is obtained using the ordinary four-point bilinear C-grid average.

At dynamically active v faces, u is obtained using the corresponding four-point average.

The Coriolis terms remain

−f0v-f_0v

and

+f0u.+f_0u.

No extrapolated cross velocity is required at constrained wall-normal momentum faces because those momentum equations are not evolved.

7. Thermal-pressure force

The thermal-pressure force is

γ∇(Dγ).\gamma\nabla(D\gamma).

At active u faces,

γu=γL+γR2,\gamma^u = \frac{\gamma_L+\gamma_R}{2},

and

(Dγ)x=(Dγ)R−(Dγ)LΔx.(D\gamma)_x = \frac{(D\gamma)_R-(D\gamma)_L}{\Delta x}.

The corresponding force is

γu(Dγ)x.\gamma^u(D\gamma)_x.

The analogous construction is used at active v faces.

Numerical zeros at constrained wall-normal momentum locations are unused placeholders.

They must not be interpreted as physical statements that

∂n(Dγ)=0,\partial_n(D\gamma)=0, ∂nγ=0,\partial_n\gamma=0,

or

∂nθ=0.\partial_n\theta=0.
8. Conservative thickness transport

Face thicknesses use arithmetic averages.

At u faces,

Du=DL+DR2,D^u = \frac{D_L+D_R}{2},

and at v faces,

Dv=DS+DN2.D^v = \frac{D_S+D_N}{2}.

The shared mass fluxes are

Fx=DuuF^x=D^u u

and

Fy=Dvv.F^y=D^v v.

Each interior face flux is constructed once and shared by the two adjacent scalar cells.

At physical walls,

Fx=0F^x=0

on west/east and

Fy=0F^y=0

on south/north.

This gives the discrete telescoping mass identity.

9. Thermal evolution

The prognostic thermal variable satisfies material advection:

γt+uγx+vγy=0.\gamma_t + u\gamma_x + v\gamma_y = 0.

Velocity is interpolated to scalar centres using adjacent bounded faces.

The gamma gradient uses the fixed connected geometric trace.

No stagewise projection of gamma is performed.

10. Relative vorticity

Native relative vorticity is

ζ=vx−uy.\zeta=v_x-u_y.

It is first evaluated at geometric C-grid corners.

Interior corners use the natural centred staggered curl.

Physical boundary corners use second-order one-sided half-cell formulas based exclusively on same-side interior data.

No opposite-wall values are used.

Scalar-centred relative vorticity is then obtained from

ζi,jc=14(ζi,j+ζi+1,j+ζi,j+1+ζi+1,j+1).\zeta^c_{i,j} = \frac14 \left( \zeta_{i,j} + \zeta_{i+1,j} + \zeta_{i,j+1} + \zeta_{i+1,j+1} \right).
11. Time integration

The model uses classical four-stage RK4.

At every RK4 stage:

wall-normal velocity values are exactly zero;
wall-normal velocity tendencies are exactly zero;
tangential velocity remains dynamically active;
cell-centred gamma is not projected;
the fixed thermal trace is used only by wall-aware thermal stencils;
wall-normal mass flux is exactly zero.

The impermeability constraint is imposed again after the final RK4 combination.

12. Initial conditions

The initial velocity is

u=v=0.u=v=0.

The free-surface displacement is a Gaussian perturbation.

The initial physical relative-density contrast uses a wall-compatible sine-product field:

θρ,0=θρ,ref+Aρsin⁡(π(x−xmin⁡)Lx)sin⁡(π(y−ymin⁡)Ly).\theta_{\rho,0} = \theta_{\rho,\mathrm{ref}} + A_\rho \sin\left( \frac{\pi(x-x_{\min})}{L_x} \right) \sin\left( \frac{\pi(y-y_{\min})}{L_y} \right).

The prognostic thermal field is initialized directly from

γ0=θρ,0Fr.\gamma_0 = \frac{\sqrt{\theta_{\rho,0}}}{Fr}.

The implementation checks

D>0,D>0, γ≥0,\gamma\ge0,

and

0≤θρ<1.0\le\theta_\rho<1.
13. Package structure
parameters.py
initializer.py
solid_wall_operators.py
trsw_rk4.py
diagnostics.py
saver.py
main.py
visualise.py

test_solid_wall_adapter.py
test_solver.py
test_diagnostics.py
test_netcdf.py

test_solid_wall_operators.py
test_solid_wall_preimplementation_validation.py

parameters.py

Defines:

physical parameters;
numerical parameters;
bounded coordinates;
staggered history arrays;
fixed thermal traces;
diagnostic tolerances;
output filename.
initializer.py

Constructs:

zero initial velocity;
Gaussian free-surface displacement;
wall-compatible thermal field;
initial admissibility checks.
solid_wall_operators.py

Contains the bounded spatial operators:

generic scalar gradients;
fixed-trace thermal gradients;
scalar-to-face interpolation;
face-to-centre interpolation;
four-point cross-velocity interpolation;
bounded velocity derivatives;
impermeability enforcement;
conservative flux divergence;
native corner vorticity;
corner-to-centre reconstruction;
Jacobian;
gradient-misalignment angle;
PV helpers;
material scalar advection.
trsw_rk4.py

Contains:

TRSW right-hand side;
bounded momentum advection;
Coriolis terms;
thermal-pressure force;
conservative thickness tendency;
material gamma tendency;
RK4 stage constraints;
completed-step admissibility checks.
diagnostics.py

Contains:

thermodynamic diagnostics;
total thickness;
signed Jacobian;
gradient-misalignment angle;
relative vorticity;
total vorticity;
potential vorticity;
theoretical PV source;
saved-time derivatives;
material PV tendency;
scalar diagnostic metrics.
saver.py

Writes staggered NetCDF output and performs the two-pass PV-budget diagnostic calculation.

main.py

Initializes, integrates, monitors, and saves the model.

visualise.py

Provides command-line visualization of:

scalar fields;
velocity magnitude;
thickness/buoyancy interaction diagnostics;
PV-budget diagnostics;
scalar diagnostic time series.
14. NetCDF layout

The output file is

trsw_cgrid_solid_wall.nc


The principal dimensions are

x
y
x_u
y_v
time


Velocity is stored as

u(time, y, x_u)
v(time, y_v, x)


while scalar fields are stored as

field(time, y, x)


This preserves the bounded C-grid staggering in the saved data.

15. Installation

The implementation requires Python 3 and the following packages:

python -m pip install numpy netCDF4 matplotlib pytest pillow

16. Running the tests

Run the implementation-dependent tests with

pytest -q \
    test_solid_wall_adapter.py \
    test_solver.py \
    test_diagnostics.py \
    test_netcdf.py


The frozen independent pre-implementation benchmark should also be run unchanged:

pytest -q \
    test_solid_wall_operators.py \
    test_solid_wall_preimplementation_validation.py


To run all tests in the directory:

pytest -q


The validated implementation package passed

32 passed


across the frozen independent benchmark and the implementation-dependent tests.

17. Running the model

Run

python main.py


The model will:

initialize the bounded state;
print the initial diagnostic summary;
integrate using classical RK4;
monitor mass, admissibility, and wall-normal velocity;
save the complete history and diagnostics to
trsw_cgrid_solid_wall.nc

18. Visualisation

Animate the free-surface displacement:

python visualise.py --mode scalar --field xi


Animate total thickness:

python visualise.py --mode scalar --field D


Animate model buoyancy:

python visualise.py --mode scalar --field theta


Animate the signed thickness-buoyancy Jacobian:

python visualise.py --mode scalar --field signed_jacobian


Animate scalar-centred velocity magnitude:

python visualise.py --mode speed


Display the principal forcing/interaction diagnostics:

python visualise.py --mode forcing


Display the PV-budget diagnostics:

python visualise.py --mode pvbudget


Plot scalar diagnostic time series:

python visualise.py --mode timeseries


Save an animation:

python visualise.py \
    --mode scalar \
    --field signed_jacobian \
    --save jacobian.gif \
    --no-show

19. Validation status

The implementation-dependent validation covers:

syntax and imports;
bounded fixed-trace derivatives;
absence of opposite-wall contamination;
exact impermeability;
exact zero wall-normal momentum tendencies;
four-point active-face cross-velocity interpolation;
conservative mass-flux telescoping;
no mutation or projection of gamma;
bounded corner-vorticity convergence;
epsilon-weighted PV;
theoretical PV-source identity;
RK4 wall constraints;
diagnostic identities;
staggered NetCDF dimensions;
NetCDF diagnostic round trips;
short-run positivity and finiteness;
short-run exact mass conservation.

The short smoke integration produced:

minimum D                     0.9926019852534294
minimum gamma                 1.0010204571179306
absolute mass drift           0.0
maximum west/east u error     0.0
maximum south/north v error   0.0

20. Validation still requiring production studies

The following are intentionally not claimed to be established by the unit-test suite:

full spatial grid convergence;
timestep convergence;
long-duration numerical stability;
long-duration positivity;
energy behaviour and energy drift;
quantitative PV-budget convergence;
sensitivity to resolution;
sensitivity to timestep;
sensitivity to initial-condition amplitude.

These are post-implementation numerical-validation studies rather than unresolved design decisions.

21. Frozen implementation rules

The implementation must not silently introduce:

periodic wrapping;
opposite-wall stencil data;
no-slip boundary conditions;
zero-normal thermal-gradient conditions;
stagewise projection of cell-centred gamma;
additional physical forcing terms;
extrapolated cross velocity at constrained wall-normal momentum faces;
reinterpretation of numerical wall placeholders as physical gradients.

The superseding solid-wall design specification remains the authoritative mathematical and numerical source of truth.


**File:** `README.md`