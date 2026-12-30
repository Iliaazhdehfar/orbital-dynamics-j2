import numpy as np

import orbit


def test_two_body_orbit_closes_after_one_period():
    y0 = orbit.circular_state(700, 51.6)
    y = orbit.rk4(y0, orbit.period(700), 5)
    assert np.linalg.norm(y[:3] - y0[:3]) < 1e-2


def test_j2_raan_rate_matches_theory():
    y0 = orbit.circular_state(700, 51.6)
    t = np.linspace(0, 86400, 1441)
    rate = np.polyfit(t, orbit.raan(orbit.reference(y0, t, True)), 1)[0]
    assert abs(rate / orbit.raan_rate_theory(700, 51.6) - 1) < 0.02
