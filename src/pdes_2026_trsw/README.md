# Minimal periodic Ripa/TRSW model

This package implements the frozen, depth-independent thermal rotating shallow-water specification.

## State and definitions

- Prognostic: `eta`, `u`, `v`, `chi = h*theta`
- Public/diagnostic buoyancy: `theta = chi/h`
- `theta = (rho_ref-rho)/rho_ref`
- `rho = rho_ref*(1-theta)`
- `h = H0 + eta - bottom`
- Static periodic bottom, flat by default
- Doubly periodic Arakawa C-grid

## Numerics

- SSP-RK2
- Adaptive C-grid CFL with `c=sqrt(g*theta*h)`
- Conservative mass and thermal-content fluxes
- MUSCL reconstruction with Van Leer limiter
- Centred thermal-pressure gradients
- Step rejection rather than depth clipping

## Equations

`eta_t + div(h*uvec) = 0`

`D uvec/Dt + f k x uvec = -g*theta*grad(eta) - 0.5*g*h*grad(theta)`

`(h*theta)_t + div(h*theta*uvec) = 0`

The last equation is numerically evolved in conservative form; it is equivalent to `Dtheta/Dt=0` for smooth positive-depth solutions.

## Run and test

```bash
python -m pip install numpy pytest
pytest -q
python thermal_swe_model.py
```

## Scope

The baseline validated configuration uses flat bottom. Non-flat periodic topography is configurable but the current scheme is not guaranteed to be well balanced. Energy is diagnostic rather than exactly conserved. The model is the minimal depth-independent Ripa/TRSW system, not the vertically linear extension proposed by Ripa (1995).
