import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "docs", "pictures"))
    os.makedirs(out_dir, exist_ok=True)

    #1. end-time error vs. tolerance (Mass-Spring, T = 2*pi)
    tol_data = np.loadtxt("output_adaptive_tol_scaling.txt")
    tols = tol_data[:, 0]
    errs = tol_data[:, 1]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(tols, errs, "o-", color="#1f77b4", linewidth=1.8, label="Adaptive BS3(2) error $\\|y(T) - y_{\\mathrm{exact}}(T)\\|_2$")
    ax.loglog(tols, (errs[-1] / tols[-1]) * tols, "k--", alpha=0.6, linewidth=1.3, label="Reference slope 1 ($\\propto \\mathrm{tol}$)")
    ax.set_xlabel("Tolerance $\\mathrm{tol}$")
    ax.set_ylabel("End-time error at $T = 2\\pi$")
    ax.set_title("Adaptive Step-Size Control: Error Proportionality to $\\mathrm{tol}$")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "adaptive_tol_scaling.png"), dpi=160)
    plt.close(fig)

    #2. Arenstorf orbit trajectory (x1, x2)
    adapt = np.loadtxt("output_arenstorf_adaptive.txt")
    rk4_eq = np.loadtxt("output_arenstorf_rk4_equal_steps.txt")
    mu = 0.012277471

    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.plot(rk4_eq[:, 1], rk4_eq[:, 2], "--", color="#d62728", alpha=0.75, linewidth=1.2,
            label=f"Constant RK4 ($N = {len(adapt)}$ steps — diverges)")
    ax.plot(adapt[:, 2], adapt[:, 3], "-", color="#1f77b4", linewidth=1.6,
            label=f"Adaptive BS3(2) ($N = {len(adapt)}$ steps, error $< 1$ km)")
    ax.plot([-mu], [0.0], "o", color="#2ca02c", markersize=9, label="Earth $(-\\mu, 0)$")
    ax.plot([1.0 - mu], [0.0], "o", color="#ff7f0e", markersize=6, label="Moon $(1-\\mu, 0)$")
    ax.plot([0.994], [0.0], "kx", markersize=7, label="Start / End $(0.994, 0)$")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$x_1$ (Earth-Moon distance units)")
    ax.set_ylabel("$x_2$ (Earth-Moon distance units)")
    ax.set_title("Arenstorf Orbit in Co-Rotating Frame ($T = 17.0652166$)")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "arenstorf_orbit.png"), dpi=160)
    plt.close(fig)

    # 3. Time-step tau(t) over time for the Arenstorf orbit
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.semilogy(adapt[:, 0], adapt[:, 1], "-", color="#1f77b4", linewidth=1.3)
    ax.set_xlabel("Time $t$ (months)")
    ax.set_ylabel("Accepted step size $\\tau(t)$ (log scale)")
    ax.set_title("Adaptive Step Size $\\tau(t)$ Along the Arenstorf Orbit")
    ax.grid(True, which="both", alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "arenstorf_timestep.png"), dpi=160)
    plt.close(fig)

    print("Saved adaptive plots to", out_dir)


if __name__ == "__main__":
    main()