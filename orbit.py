"""Two-body and J2 orbit propagation."""
import numpy as np
from scipy.integrate import solve_ivp

MU = 398600.4418        # km^3/s^2
RE = 6378.137           # km
J2 = 1.08262668e-3


def accel(r, j2=False):
    d = np.linalg.norm(r)
    a = -MU * r / d**3
    if j2:
        k = 1.5 * J2 * MU * RE**2 / d**5
        z2 = 5 * (r[2] / d) ** 2
        a = a + k * r * np.array([z2 - 1, z2 - 1, z2 - 3])
    return a


def rhs(t, y, j2):
    return np.hstack((y[3:], accel(y[:3], j2)))


def circular_state(alt, inc_deg):
    r = RE + alt
    v = np.sqrt(MU / r)
    i = np.radians(inc_deg)
    return np.array([r, 0, 0, 0, v * np.cos(i), v * np.sin(i)])


def period(alt):
    return 2 * np.pi * np.sqrt((RE + alt) ** 3 / MU)


def euler(y0, t_end, dt, j2=False):
    n = max(1, int(np.ceil(t_end / dt)))
    h, y = t_end / n, y0.copy()
    for _ in range(n):
        y = y + h * rhs(0, y, j2)
    return y


def rk4(y0, t_end, dt, j2=False):
    n = max(1, int(np.ceil(t_end / dt)))
    h, y = t_end / n, y0.copy()
    for _ in range(n):
        k1 = rhs(0, y, j2)
        k2 = rhs(0, y + h / 2 * k1, j2)
        k3 = rhs(0, y + h / 2 * k2, j2)
        k4 = rhs(0, y + h * k3, j2)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def reference(y0, t, j2=False):
    """High-accuracy DOP853 solution at times t."""
    sol = solve_ivp(rhs, (t[0], t[-1]), y0, t_eval=t, args=(j2,), method="DOP853", rtol=1e-12, atol=1e-12)
    return sol.y.T


def raan(y):
    h = np.cross(y[..., :3], y[..., 3:])
    return np.unwrap(np.arctan2(h[..., 0], -h[..., 1]))


def raan_rate_theory(alt, inc_deg):
    """First-order secular nodal regression for a circular orbit [rad/s]."""
    a = RE + alt
    n = np.sqrt(MU / a**3)
    return -1.5 * n * J2 * (RE / a) ** 2 * np.cos(np.radians(inc_deg))
