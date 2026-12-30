# Orbital Dynamics and J2 Perturbation Analysis

Effect of Earth's oblateness (J2) on a 700 km, 51.6 deg circular orbit, and a comparison of numerical integrators.

## Run
```bash
pip install -r requirements.txt
python src/main.py
python -m pytest
```

## Results
- Position difference between two-body and J2 models after 1 day: about 990 km (same initial state)
- Nodal (RAAN) rate: -4.317 deg/day numerical, -4.299 deg/day first-order theory
- RK4 error after 10 orbits: about 1e-5 km at a 5 s step, 3.1 km at 80 s
- Explicit Euler diverges at all tested steps (errors of thousands of km), so its error curve shows no useful convergence order

![J2 effect](results/j2_effect.png)
![Integrator error](results/integrator_error.png)

## Limitations
Only J2 is modelled: no drag, solar radiation pressure, third bodies or higher harmonics. The reference solution is a tight-tolerance DOP853 integration, not real tracking data.
