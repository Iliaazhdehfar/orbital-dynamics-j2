"""J2 perturbation analysis and integrator comparison."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import orbit

ALT, INC = 700.0, 51.6


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"results/{name}.png", dpi=150)
    plt.close(fig)


def main():
    y0 = orbit.circular_state(ALT, INC)
    t = np.linspace(0, 86400, 1441)
    two = orbit.reference(y0, t)
    j2 = orbit.reference(y0, t, True)

    fig, ax = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    ax[0].plot(t / 3600, np.linalg.norm(j2[:, :3] - two[:, :3], axis=1))
    ax[0].set_ylabel("Position difference [km]")
    ax[1].plot(t / 3600, np.degrees(orbit.raan(j2) - orbit.raan(j2)[0]), label="numerical")
    ax[1].plot(t / 3600, np.degrees(orbit.raan_rate_theory(ALT, INC) * t), "--", label="first-order theory")
    ax[1].set_ylabel("RAAN change [deg]")
    ax[1].set_xlabel("Time [h]")
    ax[1].legend()
    save(fig, "j2_effect")

    t_end = 10 * orbit.period(ALT)
    exact = orbit.reference(y0, np.array([0, t_end]), True)[-1]
    rows = []
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, method in (("Euler", orbit.euler), ("RK4", orbit.rk4)):
        steps = [5, 10, 20, 40, 80]
        errors = [np.linalg.norm(method(y0, t_end, h, True)[:3] - exact[:3]) for h in steps]
        ax.loglog(steps, errors, "o-", label=name)
        rows += [(name, h, f"{e:.6g}") for h, e in zip(steps, errors)]
    ax.set_xlabel("Step size [s]")
    ax.set_ylabel("Position error after 10 orbits [km]")
    ax.grid(True, which="both")
    ax.legend()
    save(fig, "integrator_error")

    num = np.degrees(np.polyfit(t, orbit.raan(j2), 1)[0]) * 86400
    theory = np.degrees(orbit.raan_rate_theory(ALT, INC)) * 86400
    with open("results/metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "step_s", "value"])
        w.writerow(["raan_rate_numerical_deg_per_day", "", f"{num:.4f}"])
        w.writerow(["raan_rate_theory_deg_per_day", "", f"{theory:.4f}"])
        w.writerow(["position_difference_after_1_day_km", "", f"{np.linalg.norm(j2[-1, :3] - two[-1, :3]):.1f}"])
        for name, h, e in rows:
            w.writerow([f"{name}_error_km", h, e])
    print(open("results/metrics.csv").read())


if __name__ == "__main__":
    main()
