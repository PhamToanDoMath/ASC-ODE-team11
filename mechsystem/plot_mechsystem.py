import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_structures(out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))

    # 1. 5-mass elastic chain snapshots
    ax = axes[0, 0]
    chain = np.loadtxt("output_mech_chain.txt")
    sample_indices = np.linspace(0, len(chain) - 1, 5, dtype=int)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(sample_indices)))
    for idx, color in zip(sample_indices, colors):
        t_val = chain[idx, 0]
        xs = np.concatenate(([0.0], chain[idx, 1:11:2]))
        ys = np.concatenate(([0.0], chain[idx, 2:11:2]))
        ax.plot(xs, ys, "o-", color=color, linewidth=1.6, markersize=4.5,
                label=f"$t = {t_val:.1f}$ s")
    ax.plot([0.0], [0.0], "ks", markersize=7, label="Fixed pivot")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    ax.set_title("5-Mass Elastic Chain Snapshots ($k = 100$ N/m)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, loc="lower left")

    # 2. Cantilevered truss crane: undeformed vs peak deflection + inset of tip y(t)
    ax = axes[0, 1]
    geom = np.loadtxt("output_mech_crane_geom.txt")
    vib = np.loadtxt("output_mech_crane_vibration.txt")
    for k, row in enumerate(geom):
        ax.plot([row[0], row[2]], [row[1], row[3]], "--", color="#7f7f7f", linewidth=1.2,
                label="Undeformed" if k == 0 else None)
        ax.plot([row[4], row[6]], [row[5], row[7]], "-", color="#1f77b4", linewidth=2.0,
                label="Peak deflection" if k == 0 else None)
    ax.plot([0.0, 0.0], [0.0, 1.0], "ks", markersize=6, label="Wall anchors")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.3, 4.4)
    ax.set_ylim(-1.65, 1.35)
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    ax.set_title("Cantilevered Truss Crane ($k = 5000$ N/m)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, loc="upper right")

    inset = ax.inset_axes([0.11, 0.09, 0.55, 0.24])
    inset.plot(vib[:, 0], vib[:, 2] * 100.0, "-", color="#d62728", linewidth=1.0)
    inset.set_xlabel("$t$ (s)", fontsize=7.5, labelpad=1)
    inset.set_ylabel("Tip $y$ (cm)", fontsize=7.5, labelpad=1)
    inset.tick_params(labelsize=7)
    inset.grid(True, alpha=0.3)

    # 3. Constrained double pendulum trajectory
    ax = axes[1, 0]
    dp = np.loadtxt("output_mech_double_pendulum.txt")
    ax.plot(dp[:, 1], dp[:, 2], "-", color="#1f77b4", linewidth=1.3, alpha=0.85,
            label="Mass $A$ ($r = 1$ m)")
    ax.plot(dp[:, 3], dp[:, 4], "-", color="#d62728", linewidth=1.1, alpha=0.8,
            label="Mass $B$")
    ax.plot([0.0], [0.0], "ks", markersize=6, label="Fixed pivot")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    ax.set_title("Constrained Double Pendulum ($t \\in [0, 10]$ s)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper left")

    # 4. 3D spinning top: CM height z_cm(t) spinning vs non-spinning + precession inset
    ax = axes[1, 1]
    top_spin = np.loadtxt("output_mech_spinning_top.txt")
    top_zero = np.loadtxt("output_mech_top_nonspinning.txt")
    ax.plot(top_spin[:, 0], top_spin[:, 3], "-", color="#1f77b4", linewidth=1.6,
            label="Spinning ($\\omega_0 = 30$ rad/s)")
    ax.plot(top_zero[:, 0], top_zero[:, 3], "--", color="#d62728", linewidth=1.5,
            label="Non-spinning ($\\omega_0 = 0$)")
    ax.axhline(0.0, color="k", linewidth=0.8, alpha=0.4)
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel("Center-of-mass height $z_{\\mathrm{cm}}$ (m)")
    ax.set_title("3D Spinning Top (Kreisel): Gyroscopic Stability")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower left")

    inset2 = ax.inset_axes([0.55, 0.25, 0.40, 0.42])
    inset2.plot(top_spin[:, 1], top_spin[:, 2], "-", color="#2ca02c", linewidth=1.1)
    inset2.plot([0.0], [0.0], "kx", markersize=5)
    inset2.set_aspect("equal", adjustable="box")
    inset2.set_title("Precession $(x_{\\mathrm{cm}}, y_{\\mathrm{cm}})$", fontsize=7.5)
    inset2.tick_params(labelsize=6.5)
    inset2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mech_structures.png"), dpi=160)
    plt.close(fig)


def plot_pendulum_energy(out_dir):
    data = np.loadtxt("output_mech_pendulum_energy.txt")
    t_per = data[:, 0]
    e_ee = data[:, 1]
    e_ie = data[:, 2]
    e_cn = data[:, 3]
    e_sv = data[:, 4]
    e0 = e_cn[0]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: Normalized energy E(t)/E0 across all four methods
    ax = axes[0]
    valid_ee = np.isfinite(e_ee)
    ax.plot(t_per[valid_ee], e_ee[valid_ee] / e0, "-", color="#1f77b4", linewidth=1.3,
            label="Explicit Euler")
    ax.plot(t_per, e_ie / e0, "-", color="#ff7f0e", linewidth=1.4,
            label="Implicit Euler")
    ax.plot(t_per, e_cn / e0, "-", color="#2ca02c", linewidth=1.6,
            label="Crank–Nicolson")
    ax.plot(t_per, e_sv / e0, "--", color="#d62728", linewidth=1.3,
            label="Störmer–Verlet")
    ax.set_ylim(-0.05, 2.5)
    ax.set_xlabel("Time (periods $t / T$)")
    ax.set_ylabel("Normalized energy $E(t) / E_0$")
    ax.set_title("Nonlinear Pendulum Energy Over 1000 Periods")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=9)

    # Right: Relative energy error |E(t) - E0| / E0 for CN and SV
    ax = axes[1]
    ax.semilogy(t_per[1:], np.maximum(np.abs(e_cn[1:] - e0) / e0, 1e-16),
                "-", color="#2ca02c", linewidth=1.2, alpha=0.85, label="Crank–Nicolson")
    ax.semilogy(t_per[1:], np.maximum(np.abs(e_sv[1:] - e0) / e0, 1e-16),
                "-", color="#d62728", linewidth=1.2, alpha=0.85, label="Störmer–Verlet")
    ax.set_xlabel("Time (periods $t / T$)")
    ax.set_ylabel("Relative energy error $|E(t) - E_0| / E_0$")
    ax.set_title("Bounded Energy Error Without Secular Drift")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mech_pendulum_energy.png"), dpi=160)
    plt.close(fig)


def plot_verlet_stability(out_dir):
    data = np.loadtxt("output_mech_verlet_stability.txt")
    ns = data[:, 0]
    tau_theory = data[:, 3]
    tau_emp = data[:, 4]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(ns, tau_theory, "s--", color="#1f77b4", linewidth=1.6, markersize=7,
            label="Theoretical limit $\\tau_{\\max} = 2 / \\omega_{\\max}$")
    ax.plot(ns, tau_emp, "o-", color="#d62728", linewidth=1.6, markersize=6,
            label="Empirical Störmer–Verlet stability limit")
    ax.axhline(0.1, color="k", linestyle=":", linewidth=1.0, alpha=0.6,
               label="Infinite-chain asymptote $1/\\sqrt{k/m} = 0.1$ s")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Chain length $N$ (number of masses)")
    ax.set_ylabel("Maximum stable time-step $\\tau_{\\max}$ (s)")
    ax.set_title("Störmer–Verlet Stability Limit on Mass–Spring Chain ($k = 100, m = 1$)")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mech_verlet_stability.png"), dpi=160)
    plt.close(fig)


def plot_dae_pendulum(out_dir):
    d1 = np.loadtxt("output_mech_dae_pendulum_rho1.txt")
    d08 = np.loadtxt("output_mech_dae_pendulum_rho08.txt")

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True)

    # Top: constraint |c(x)|
    ax = axes[0]
    ax.semilogy(d1[1:, 0], np.maximum(np.abs(d1[1:, 3]), 1e-16), "-",
                color="#d62728", linewidth=1.3, label="$\\rho^\\infty = 1.0$")
    ax.semilogy(d08[1:, 0], np.maximum(np.abs(d08[1:, 3]), 1e-16), "--",
                color="#1f77b4", linewidth=1.4, label="$\\rho^\\infty = 0.8$")
    ax.set_ylabel("Constraint residual $|c(x)|$")
    ax.set_title("Pendulum as DAE: Constraint Violation and Lagrange Multiplier ($\\Delta t = 0.01$ s)")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(fontsize=9.5)

    # Bottom: Lagrange multiplier lambda(t)
    ax = axes[1]
    ax.plot(d1[:, 0], d1[:, 4], "-", color="#d62728", alpha=0.8, linewidth=1.0,
            label="$\\lambda(t)$ ($\\rho^\\infty = 1.0$, unstable)")
    if d1[-1, 0] < d08[-1, 0] - 1e-6:
        ax.plot(d1[-1, 0], d1[-1, 4], "rx", markersize=8, markeredgewidth=2.0,
                label=f"Last converged step ($t = {d1[-1, 0]:.2f}$ s)")
    ax.plot(d08[:, 0], d08[:, 4], "-", color="#1f77b4", linewidth=1.7,
            label="$\\lambda(t)$ ($\\rho^\\infty = 0.8$)")
    ax.plot(d08[:, 0], d08[:, 5], "k--", linewidth=1.2,
            label=r"Reference $3mgy/(2l^2)$ ($\rho^\infty = 0.8$)")
    ax.set_yscale("symlog", linthresh=20)
    ax.set_yticks([-400, -100, -20, 0, 20, 100, 400],
                  labels=["−400", "−100", "−20", "0", "20", "100", "400"])
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel(r"Lagrange multiplier $\lambda(t)$" "\n(symmetric log scale)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=9.0, loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mech_dae_pendulum.png"), dpi=160)
    plt.close(fig)


def main():
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "docs", "pictures"))
    os.makedirs(out_dir, exist_ok=True)
    plot_structures(out_dir)
    plot_pendulum_energy(out_dir)
    plot_verlet_stability(out_dir)
    plot_dae_pendulum(out_dir)
    print("Saved mechanical system plots to", out_dir)


if __name__ == "__main__":
    main()
