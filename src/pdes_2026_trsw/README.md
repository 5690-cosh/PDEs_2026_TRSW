README_visualisation_update.md
# Solid-Wall TRSW Visualisation Update

This update extends the visualisation, diagnostic, and NetCDF-output
capabilities of the bounded solid-wall Thermal Rotating Shallow-Water
(TRSW) model.

The frozen solid-wall problem setup and numerical-design specification
remains authoritative.

The update does **not** change:

- the governing TRSW equations;
- the prognostic variables;
- the bounded Arakawa C-grid;
- the solid-wall boundary conditions;
- the fixed connected thermal trace;
- the RK4 time integrator;
- the conservative thickness transport;
- the momentum discretisation;
- the frozen independent pre-implementation benchmark.

The changes are restricted to:

- additional diagnostics;
- additional saved NetCDF fields;
- additional visualisation modes;
- implementation-dependent tests for those additions.

---

# 1. Revised files

The visualisation update changes the following Python modules:

```text
diagnostics.py
saver.py
visualise.py


and adds the following implementation-dependent tests:

test_diagnostics_visualisation.py
test_netcdf_visualisation.py
test_visualise.py


The following frozen independent benchmark files must remain unchanged:

test_solid_wall_operators.py
test_solid_wall_preimplementation_validation.py


The core model modules are also unchanged by this update:

parameters.py
initializer.py
solid_wall_operators.py
trsw_rk4.py
main.py

2. New gradient diagnostics

The revised diagnostics save the components and magnitudes of the total-thickness and model-buoyancy gradients.

The new fields are:

D_x
D_y
grad_D_magnitude

theta_x
theta_y
grad_theta_magnitude


All six fields are scalar-centred and are stored in NetCDF as

(time, y, x)

2.1 Total-thickness gradient

Total thickness remains

D=Dref+ξ.D = D_{\mathrm{ref}} + \xi.

The saved gradient components are

Dx=∂D∂x,D_x = \frac{\partial D}{\partial x},

and

Dy=∂D∂y.D_y = \frac{\partial D}{\partial y}.

The magnitude is

∣∇D∣=Dx2+Dy2.|\nabla D| = \sqrt{ D_x^2 + D_y^2 }.

The thickness gradient uses the generic bounded scalar-gradient operator.

No artificial scalar boundary trace is introduced for DD.

2.2 Thermal gradient

The model buoyancy remains

θ=γ2.\theta = \gamma^2.

The saved thermal-gradient components are

θx=∂θ∂x,\theta_x = \frac{\partial\theta}{\partial x},

and

θy=∂θ∂y.\theta_y = \frac{\partial\theta}{\partial y}.

The magnitude is

∣∇θ∣=θx2+θy2.|\nabla\theta| = \sqrt{ \theta_x^2 + \theta_y^2 }.

Unlike DD, the thermal field uses the frozen connected geometric boundary trace

θ∣∂Ω=Cθ.\theta|_{\partial\Omega} = C_\theta.

Therefore the thermal gradient is evaluated using the fixed-trace bounded operator.

The cell-centred prognostic field gamma is not projected or overwritten.

3. Thickness-buoyancy Jacobian

The signed Jacobian remains

J(D,θ)=Dxθy−Dyθx.J(D,\theta) = D_x\theta_y - D_y\theta_x.

The revised diagnostics calculate this quantity from the same saved gradient components used for

D_x
D_y
theta_x
theta_y


so that the saved gradient fields and saved Jacobian remain numerically consistent.

The theoretical TRSW PV source remains

Sq=J(D,θ)2D.S_q = \frac{J(D,\theta)}{2D}.
4. New energy diagnostics

The update implements the frozen-design energy diagnostic

E=12∫Ω[ϵD(uc2+vc2)+γ2D2] dA.E = \frac12 \int_\Omega \left[ \epsilon D \left( u_c^2 + v_c^2 \right) + \gamma^2D^2 \right] \,dA.

The energy is separated into two contributions.

4.1 Kinetic contribution
EK=12∫ΩϵD(uc2+vc2) dA.E_K = \frac12 \int_\Omega \epsilon D \left( u_c^2 + v_c^2 \right) \,dA.

The saved NetCDF variable is

energy_kinetic

4.2 Thermal/potential contribution
ET=12∫Ωγ2D2 dA.E_T = \frac12 \int_\Omega \gamma^2D^2 \,dA.

The saved NetCDF variable is

energy_thermal

4.3 Total energy

The total diagnostic is

E=EK+ET.E = E_K + E_T.

The saved NetCDF variable is

energy_total


The three energy variables are stored as scalar time series:

energy_kinetic(time)
energy_thermal(time)
energy_total(time)


The implementation does not claim exact discrete energy conservation.

Energy is used as a numerical and physical diagnostic.

5. Scalar-centred velocity used by diagnostics

The model velocity remains stored on the bounded Arakawa C-grid.

The zonal velocity is stored as

u(time, y, x_u)


and the meridional velocity as

v(time, y_v, x)


For energy and circulation visualisation, velocity is reconstructed at scalar centres using adjacent bounded faces.

For uu,

uc=12(uW+uE).u_c = \frac12 \left( u_W + u_E \right).

For vv,

vc=12(vS+vN).v_c = \frac12 \left( v_S + v_N \right).

No periodic roll or opposite-wall interpolation is used.

6. Revised NetCDF output

The existing staggered NetCDF layout is preserved.

Prognostic variables
u(time, y, x_u)
v(time, y_v, x)

xi(time, y, x)
gamma(time, y, x)

Existing scalar diagnostics
D
theta
theta_rho
rho

misalignment_angle
signed_jacobian

relative_vorticity
total_vorticity
potential_vorticity

pv_source
material_pv_tendency
pv_budget_residual

New scalar gradient diagnostics
D_x
D_y
grad_D_magnitude

theta_x
theta_y
grad_theta_magnitude


These use

(time, y, x)


dimensions.

Existing scalar diagnostic time series
signed_jacobian_rms
vorticity_rms
vorticity_max_abs
enstrophy

pv_source_rms
material_pv_tendency_rms
pv_budget_residual_rms

New energy time series
energy_kinetic
energy_thermal
energy_total


These use

(time,)


dimensions.

7. Important requirement after installing the update

Existing NetCDF files created by the older saver.py do not contain the new gradient and energy variables.

After replacing

diagnostics.py
saver.py
visualise.py


rerun the model:

python main.py


This regenerates

trsw_cgrid_solid_wall.nc


with the new diagnostics.

8. Existing visualisation modes

The following modes remain available.

8.1 Scalar field animation

Example:

python visualise.py --mode scalar --field xi


Other examples:

python visualise.py --mode scalar --field D

python visualise.py --mode scalar --field theta

python visualise.py --mode scalar --field relative_vorticity

python visualise.py --mode scalar --field potential_vorticity


The newly saved gradient fields can also be displayed:

python visualise.py --mode scalar --field D_x

python visualise.py --mode scalar --field D_y

python visualise.py --mode scalar --field grad_D_magnitude

python visualise.py --mode scalar --field theta_x

python visualise.py --mode scalar --field theta_y

python visualise.py --mode scalar --field grad_theta_magnitude

8.2 Velocity magnitude
python visualise.py --mode speed


The speed is calculated from scalar-centred bounded velocities:

∣u∣=uc2+vc2.|\mathbf u| = \sqrt{ u_c^2 + v_c^2 }.
8.3 Forcing-response diagnostics
python visualise.py --mode forcing


This displays:

misalignment_angle
signed_jacobian
relative_vorticity
potential_vorticity


This mode is useful for examining the sequence

∇D,∇θ→J(D,θ)→PV generation→vorticity/circulation.\nabla D,\nabla\theta \rightarrow J(D,\theta) \rightarrow \text{PV generation} \rightarrow \text{vorticity/circulation}.
8.4 PV-budget diagnostics
python visualise.py --mode pvbudget


This displays:

pv_source
material_pv_tendency
pv_budget_residual


The theoretical source and diagnosed material tendency use a comparable signed colour scale.

8.5 Diagnostic time series
python visualise.py --mode timeseries


The revised time-series figure includes:

Jacobian RMS;
PV-source RMS;
material-PV-tendency RMS;
PV-budget-residual RMS;
vorticity RMS;
maximum absolute vorticity;
enstrophy;
kinetic energy;
thermal/potential energy;
total energy.
9. New 3-D surface mode

Standalone animated 3-D surfaces are now available.

The approved fields are:

xi
D
theta


No other fields are accepted by surface mode.

9.1 Free-surface displacement
python visualise.py --mode surface --field xi


This displays

ξ(x,y,t).\xi(x,y,t).
9.2 Total thickness
python visualise.py --mode surface --field D


This displays

D(x,y,t).D(x,y,t).
9.3 Model buoyancy
python visualise.py --mode surface --field theta


This displays

θ(x,y,t).\theta(x,y,t).

The 3-D surface is intentionally standalone.

The Jacobian is not placed beneath the surface.

10. New signed Jacobian mode

A dedicated two-dimensional signed Jacobian animation is available:

python visualise.py --mode jacobian


This displays

J(D,θ)=Dxθy−Dyθx.J(D,\theta) = D_x\theta_y - D_y\theta_x.

The colour scale is:

diverging;
symmetric about zero;
centred exactly at zero.

This makes positive and negative thickness-buoyancy interactions directly comparable.

11. New circulation/quiver mode

The revised visualiser can display scalar-centred velocity vectors over a selected scalar background.

The approved backgrounds are:

xi
D
relative_vorticity

11.1 Velocity over free-surface displacement
python visualise.py --mode quiver --field xi

11.2 Velocity over total thickness
python visualise.py --mode quiver --field D

11.3 Velocity over relative vorticity
python visualise.py \
    --mode quiver \
    --field relative_vorticity


The arrows represent

(uc,vc).(u_c,v_c).

They are reconstructed only from adjacent bounded C-grid faces.

11.4 Control arrow density

Use

--arrow-stride


to reduce the number of arrows.

For example:

python visualise.py \
    --mode quiver \
    --field relative_vorticity \
    --arrow-stride 6


A larger value produces fewer arrows.

12. New energy mode

Plot the three frozen-design energy diagnostics with:

python visualise.py --mode energy


The figure contains:

energy_kinetic
energy_thermal
energy_total


corresponding to

EK,ET,EK+ET.E_K, \qquad E_T, \qquad E_K+E_T.

This mode is intended for examining energy behaviour and drift during numerical-validation studies.

13. Animation stride

Long simulations may contain many saved records.

Use

--stride


to display only every nn-th saved record.

For example:

python visualise.py \
    --mode jacobian \
    --stride 10


The final saved record is retained even when it does not fall exactly on the requested stride.

14. Saving animations
GIF

Example:

python visualise.py \
    --mode surface \
    --field xi \
    --save xi_surface.gif \
    --no-show


GIF output requires Pillow.

Install it with:

python -m pip install pillow

MP4

Example:

python visualise.py \
    --mode quiver \
    --field relative_vorticity \
    --save circulation.mp4 \
    --no-show


MP4 output requires FFmpeg.

If FFmpeg is unavailable, use GIF output instead.

15. Saving static energy and time-series figures

The energy and timeseries modes produce static figures rather than animations.

For example:

python visualise.py \
    --mode energy \
    --save energy.png \
    --no-show


and

python visualise.py \
    --mode timeseries \
    --save diagnostics.png \
    --no-show

16. Recommended visualisation workflow

For a new scientific experiment, a useful sequence is:

Step 1 — inspect the free surface
python visualise.py --mode surface --field xi


and

python visualise.py --mode scalar --field xi

Step 2 — inspect total thickness
python visualise.py --mode surface --field D


and

python visualise.py --mode scalar --field grad_D_magnitude

Step 3 — inspect buoyancy
python visualise.py --mode surface --field theta


and

python visualise.py --mode scalar --field grad_theta_magnitude

Step 4 — inspect thickness-buoyancy interaction
python visualise.py --mode jacobian


and

python visualise.py --mode forcing

Step 5 — inspect circulation
python visualise.py \
    --mode quiver \
    --field relative_vorticity


and

python visualise.py --mode speed

Step 6 — inspect the PV budget
python visualise.py --mode pvbudget

Step 7 — inspect energy behaviour
python visualise.py --mode energy

Step 8 — inspect complete scalar diagnostics
python visualise.py --mode timeseries

17. Scientific interpretation

The principal scientific chain remains

ξ→D→∇D,\xi \rightarrow D \rightarrow \nabla D,

together with

θ→∇θ.\theta \rightarrow \nabla\theta.

Their interaction is measured by

J(D,θ)=Dxθy−Dyθx.J(D,\theta) = D_x\theta_y - D_y\theta_x.

The theoretical PV source is

Sq=J(D,θ)2D.S_q = \frac{J(D,\theta)}{2D}.

The resulting dynamical response can then be examined through:

material PV tendency;
PV-budget residual;
relative vorticity;
velocity magnitude;
velocity vectors;
enstrophy;
energy behaviour.

The new visualisation modes are intended to make this chain easier to inspect without changing the underlying model.

18. Verification

After installing the revised modules, run:

python -m pytest -q \
    test_diagnostics_visualisation.py \
    test_netcdf_visualisation.py \
    test_visualise.py


Then run the complete project test suite:

python -m pytest -q


The frozen independent benchmark files must remain unchanged.

19. What the new tests verify
test_diagnostics_visualisation.py

Checks:

generic bounded DD gradients;
fixed-trace bounded θ\theta gradients;
gradient-magnitude identities;
Jacobian consistency;
connected thermal-trace behaviour;
adjacent-face velocity centring;
kinetic-energy definition;
thermal/potential-energy definition;
total-energy decomposition;
zero kinetic energy for a resting state.
test_netcdf_visualisation.py

Checks:

staggered NetCDF dimensions remain unchanged;
new gradient fields exist;
gradient fields use (time,y,x);
energy fields exist;
energy fields use (time,);
gradient identities survive the NetCDF round trip;
energy decomposition survives the NetCDF round trip;
gradient metadata records the correct bounded operators;
energy metadata records the frozen definition;
no periodic wrapping is introduced;
the connected thermal-trace treatment remains documented.
test_visualise.py

Checks:

3-D surface mode accepts only xi, D, and theta;
quiver mode accepts only xi, D, and relative_vorticity;
scalar-centred velocities use adjacent bounded faces;
opposite-wall values cannot contaminate local velocity centring;
the signed Jacobian uses a zero-centred diverging colour scale;
malformed staggered velocity arrays are rejected.
20. Verification before scientific interpretation

Passing the unit tests does not by itself establish production-quality numerical convergence.

Before interpreting a parameter experiment scientifically, also check:

exact wall-normal impermeability;
mass conservation;
positivity of DD;
non-negativity and finiteness of γ\gamma;
spatial grid convergence;
timestep convergence;
saved-output convergence for qtq_t;
PV-budget residual convergence;
energy drift;
sensitivity to resolution and timestep.

The energy diagnostic is particularly useful for item 9, but the current centred/RK4 discretisation is not claimed to conserve energy exactly.

21. Frozen implementation rules remain unchanged

This visualisation update must not be interpreted as permission to introduce:

periodic wrapping;
opposite-wall stencil data;
no-slip boundary conditions;
zero-normal thermal-gradient conditions;
stagewise projection of cell-centred gamma;
additional physical forcing terms;
additional energy terms;
extrapolated cross velocity at constrained wall-normal momentum faces;
reinterpretation of numerical wall placeholders as physical gradients.

The frozen solid-wall TRSW design remains the authoritative mathematical and numerical specification.

