# Determining Bubble Wall Velocity from Entropy Production

This repository implements the entropy-production method for bubble wall velocities described in our paper ([arXiv:2612.31337](https://arxiv.org/abs/2612.31337)). It combines hydrodynamic matching and microscopic entropy production to search for steady deflagration, hybrid, and detonation solutions. The implementation supports general and template equations of state. If you use this code or build on these calculations, please cite the paper and this repository.

## Singlet model examples

- `python benchmarks.py` calculates the transition properties, wall widths, and wall velocities for BP1 and BP2 and writes `output/benchmarks.csv`. [Benchmark driver](benchmarks.py)
- `bash run_scan.sh` calls `generate_scan_points.py` to draw the parameter points, then runs `scan.py` to calculate the transition properties and wall velocities in `output/vw_scan.csv`. Pass a worker count to `run_scan.sh` to run points in parallel. [Scan workflow](run_scan.sh)

The WallGo wall velocities used for comparison in the paper come from separate calculations.

## Adapting the method to another phase transition

Start from the model implementation in `Z2_model.py`. [Singlet model implementation](Z2_model.py)

### 1. What you must provide

- **Fields, parameters, and effective potential.** Set your field count and parameters in `init()` and implement your finite-temperature effective potential $V_{\mathrm{eff}}(\phi,T)$ in `Vtot()`. Include radiation from plasma species whose free energy is absent from your thermal potential. If you reuse the example's loop calculation, replace its tree potential, mass spectrum, degrees of freedom, and counterterms with those of your model.
- **Transport particles.** In `entropy_species()`, define the species contributing to friction, their statistics and degrees of freedom, and how their masses depend on the phase minima. For a constant thermal term, include $m_{\mathrm{th}}^2$ in the total mass squared on each side and pass it as `thermal_mass_sq`.
- **Relaxation times.** Supply $T\tau_{\mathrm{phys}}$ for each transport species used in the near-LTE or interpolated calculation. To use the example drivers, set these dimensionless values in `default_entropy_tau()` using the names from `entropy_species()`. The ballistic calculation also uses the positive entries of this mapping to select its species.

#### The relaxation-time example

Run `python relaxationTime.py` with WallGo available to estimate the relaxation times for the left- and right-handed top quarks and electroweak gauge bosons. The script uses the supplied QCD and weak collision integrals to match the near-LTE pressure correction from the full collision operator to the relaxation-time approximation. It prints $T\tau_{\mathrm{phys}}$ in `particleList` order. [Relaxation-time script](relaxationTime.py), [collision data](collisions/Collision_QCD+Weak/), [arXiv:2411.04970](https://arxiv.org/abs/2411.04970), [arXiv:2510.27691](https://arxiv.org/abs/2510.27691).

To estimate the coefficients for your model with this script, update `particleList`, the particle mass functions and derivatives, the ratios $m_{\mathrm{th}}^2/T^2$ in `thermalMassesSq`, and the source weights in `dfeqMsq`. Set `collisionPath` to your model's collision integrals and match their particle names and momentum basis size `N`. Generate the integrals from your model's scattering matrix elements with [WallGoCollision](https://github.com/Wall-Go/WallGoCollision).

The example evaluates the momentum integrals at a fixed temperature and uses squared coupling weights for vacuum masses proportional to a common scalar field. For general wall profiles, use the local momentum integrals and the mass-squared derivatives along the wall in the pressure-matching expression derived in the paper's relaxation-time appendix.

### 2. What you may need to adapt

- **Phase tracing and transition selection.** Adjust the seeds and temperature range in `getPhases()` if they are unsuitable for your fields or the trace misses a phase. If the default selection picks a different transition, pass the desired phase pair as `transition=` to `find_Tn()`. Use `action_target=` if your nucleation criterion calls for a different threshold in $S_3/T$.
- **Phase minima and wall width.** For minima away from the field axes, use `EOSGeneral` in `build_eos()` with seeds, bounds, and temperature ranges that follow both phases. If the example's Higgs projection is unsuitable for your wall, adapt `wall_width()` to your tunneling path or pass an independently calculated width as `L`. If you choose the template equation of state, set `alN`, `cb2`, and `cs2` in `template_params`, plus `psiN` if the enthalpy ratio differs from one. [Equation-of-state routines](eos.py)
- **Entropy integrals.** Adapt `near_lte_wall_integral()` if you need a vacuum mass profile other than the $\tanh$ profile with a constant thermal mass squared. Adapt the ballistic calculation for species that become lighter across the wall. The included ballistic integrals assume $m_-\geq m_+$, with $m_-$ the mass behind the wall. [Entropy integrals](entropy_production.py)
- **Example drivers.** If you use `benchmarks.py` for your model, change the factory call and benchmark parameters. If you use the scan workflow, update the sampled parameters in `generate_scan_points.py` and the CSV reader, model construction, and singlet-specific cuts in `scan.py`.

### 3. What the code computes

1. `getPhases()` traces the minima of $V_{\mathrm{eff}}$ as functions of temperature. `find_Tn()` solves the nucleation condition for the chosen transition and stores $T_n$, the bounce, and the two minima at nucleation.
2. With the general equation of state, `build_eos()` sets up the EOS objects for both phases. `EOSGeneral` and its axis-restricted subclass derive pressure, enthalpy, and sound speed from the free energy at each minimum, $p_\pm(T)=-V_{\mathrm{eff}}(\phi_\pm(T),T)$. When the solver needs a width, `wall_width()` estimates $L$ from the potential and stored tunneling path.
3. For each trial velocity, the hydrodynamic solver computes the fluid velocities and temperatures on both sides of the wall. With the general EOS, `entropy_species()` evaluates the particle masses at the phase minima at $T_+$ and $T_-$. The entropy routines then evaluate the source. `find_vw()` searches for a steady wall velocity where the source matches the entropy flux jump, and `find_detonation_solution()` can search for a higher detonation root. [Hydrodynamic solver](hydrodynamics.py)
