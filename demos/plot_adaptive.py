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
    stride = 12
    rk4_points = rk4_eq[stride::stride]
    adaptive_points = adapt[stride - 1::stride]

    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.scatter(rk4_points[:, 1], rk4_points[:, 2], s=8, color="#b33b38", alpha=0.75, linewidths=0,
               label=rf"Constant RK4 ($\tau = {rk4_eq[1, 0]:.4f}$ months)")
    ax.scatter(adaptive_points[:, 2], adaptive_points[:, 3], s=8, color="#1f77b4", alpha=0.75, linewidths=0,
               label="Adaptive Bogacki–Shampine 3(2)")
    ax.plot([-mu], [0.0], "o", color="#2ca02c", markersize=9, label="Earth $(-\\mu, 0)$")
    ax.plot([1.0 - mu], [0.0], "o", color="#ff7f0e", markersize=6, label="Moon $(1-\\mu, 0)$")
    ax.plot([0.994], [0.0], "kx", markersize=7, label="Initial position $(0.994, 0)$")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$x_1$ (Earth-Moon distance units)")
    ax.set_ylabel("$x_2$ (Earth-Moon distance units)")
    ax.set_title("Arenstorf Orbit in Co-Rotating Frame ($T = 17.0652166$)\n"
                 f"Every {stride}th time step shown")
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

    # 4. Oregonator concentrations on [0, 300] (logarithmic scale)
    oreg_imp = np.loadtxt("output_oregonator_implicit.txt")
    oreg_exp = np.loadtxt("output_oregonator_bs32.txt")

    species = [
        (2, "$c_1\\;([\\mathrm{BrO}_3^-])$", "#1f77b4"),
        (3, "$c_2\\;([\\mathrm{Br}^-])$",     "#ff7f0e"),
        (4, "$c_3\\;([\\mathrm{HBrO}_2])$",   "#2ca02c"),
        (5, "$c_4\\;([\\mathrm{HOBr}])$",     "#d62728"),
        (6, "$c_5\\;([\\mathrm{Ce}^{4+}])$",  "#9467bd"),
    ]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for col, label, color in species:
        ax.semilogy(oreg_imp[:, 0], np.maximum(oreg_imp[:, col], 1e-15),
                    "-", color=color, linewidth=1.6, label=label)
        ax.semilogy(oreg_exp[::200, 0], np.maximum(oreg_exp[::200, col], 1e-15),
                    "o", color=color, markersize=2.5, alpha=0.55)

    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Concentration $c_i(t)$ (log scale)")
    ax.set_title("Oregonator Belousov-Zhabotinsky Oscillations ($t \\in [0, 300]$, solid: IE+RadauIIA2, dots: BS32)")
    ax.set_ylim(1e-12, 1.0)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper right", ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "oregonator_concentrations.png"), dpi=160)
    plt.close(fig)

    # 5. Oregonator adaptive step-size comparison: Implicit IE+RadauIIA2 vs Explicit BS32
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.semilogy(oreg_imp[1:, 0], oreg_imp[1:, 1], "-", color="#1f77b4", linewidth=1.4,
                label="Implicit Euler + Radau IIA (2-stage, L-stable)")
    ax.semilogy(oreg_exp[1:, 0], oreg_exp[1:, 1], "-", color="#d62728", alpha=0.75, linewidth=1.0,
                label="Explicit Bogacki-Shampine 3(2)")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Step size $\\tau(t)$ (log scale)")
    ax.set_title("Stiff Oregonator: Step Size $\\tau(t)$ Controlled by Accuracy vs. Stability")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "oregonator_timestep.png"), dpi=160)
    plt.close(fig)

    print("Saved adaptive plots to", out_dir)


if __name__ == "__main__":
    main()
