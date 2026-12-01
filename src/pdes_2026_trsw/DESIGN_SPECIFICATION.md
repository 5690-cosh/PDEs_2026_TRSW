# Updated model design

## Physical model

The implementation is the minimal depth-independent Ripa/TRSW system. The denser passive/reference layer has constant density `rho_ref`; the active layer has depth-averaged density `rho(x,y,t)`. Dimensionless buoyancy is

`theta = (rho_ref-rho)/rho_ref`, with local reduced gravity `g*theta`.

The prognostic numerical state is `(eta,u,v,chi)`, where `chi=h*theta`. Public buoyancy remains `theta=chi/h`. Geometry is `h=H0+eta-bottom`, with static configurable periodic bottom.

Equations:

- `eta_t + div(h*uvec) = 0`
- `D uvec/Dt + f k x uvec = -g*theta*grad(eta) - 0.5*g*h*grad(theta)`
- `chi_t + div(chi*uvec) = 0`

## Numerical method

- Doubly periodic Arakawa C-grid
- Cell-centred `eta,h,chi,theta,bottom`
- East-face `u`; north-face `v`; corner vorticity
- MUSCL reconstruction with the Van Leer limiter
- Conservative mass and thermal-content fluxes
- Van Leer-limited advective-form momentum transport with defined C-grid cross-velocity interpolation
- Centred pressure gradients
- SSP-RK2 and adaptive 2-D CFL with face-interpolated wave speed
- Stage rejection and timestep halving; no silent depth clipping

## Diagnostics

- Density, reduced gravity, thickness, vorticity and thickness PV
- Jacobian `J(h,theta)` and predicted flat-bottom PV source `g*J/(2h)`
- Masked gradient-alignment diagnostics
- Kinetic, potential and total energy
- Mass, thermal-content and energy drift

## Current limitations

- Momentum remains primitive/advective rather than conservative.
- The scheme is not guaranteed to be energy-conserving or well-balanced over non-flat topography.
- MUSCL-Van-Leer reduces but does not eliminate numerical diffusion.
- Baseline validated experiments use flat bottom.
- A full PV material-derivative residual and restart/NetCDF infrastructure remain future extensions.
