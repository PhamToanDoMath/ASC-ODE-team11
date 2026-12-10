import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(tag):
    return np.loadtxt(f"output_{tag}.txt")


def plot_convergence(out_dir):
    data = np.genfromtxt("convergence_2pi.csv", delimiter=",", names=True,
                         dtype=None, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, label, marker in [
        ("ExplicitEuler", "Explicit Euler", "o"),
        ("ImplicitEuler", "Implicit Euler", "+"),
        ("ImprovedEuler", "Improved Euler", "s"),
        ("CrankNicolson", "Crank–Nicolson", "^"),
    ]:
        rows = data[data["method"] == name]
        ax.loglog(rows["tau"], rows["error"], marker=marker, label=label)
    ax.set(title=r"Unit mass–spring oscillator at $T=2\pi$",
           xlabel=r"Step size $\tau=2\pi/N$", ylabel="Final-state error (Euclidean norm)")
    ax.legend()
    ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "convergence_2pi.png"), dpi=160)
    plt.close(fig)


def main():
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "docs", "pictures"))
    os.makedirs(out_dir, exist_ok=True)

    methods = [
        ("ee",   "Explicit Euler",  "#d62728", "-"),
        ("ie",   "Implicit Euler",  "#1f77b4", "-"),
        ("cn",   "Crank-Nicolson",  "#2ca02c", "-"),
        ("impe", "Improved Euler",  "#ff7f0e", "--"),
    ]

    # 1. Time evolution comparison on T = 4*pi (N = 100 vs N = 400)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    t_fine = np.linspace(0, 4 * np.pi, 1000)

    for ax, N in zip(axes, [100, 400]):
        ax.plot(t_fine, np.cos(t_fine), "k:", linewidth=1.6, label="Exact cos(t)")
        for code, label, color, ls in methods:
            d = load(f"{code}_T4pi_N{N}")
            ax.plot(d[:, 0], d[:, 1], linestyle=ls, color=color, linewidth=1.5, label=label)
        ax.set_ylabel("Position $y_0(t)$")
        ax.set_title(f"Mass-Spring Position Evolution ($T = 4\\pi$, $N = {N}$, $\\tau = {4*np.pi/N:.4f}$)")
        ax.grid(True, alpha=0.35)
        ax.legend(loc="upper left", ncol=3, fontsize=9)

    axes[-1].set_xlabel("Time $t$")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "comparison_time_evolution.png"), dpi=160)
    plt.close(fig)

    # 2. Phase space comparison across time-steps (T = 4*pi for N=50, 100, 400 + long-time T = 40*pi, N=2000)
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    theta = np.linspace(0, 2 * np.pi, 400)
    panels = [
        (axes[0, 0], "T4pi",  50,   "$T = 4\\pi,\\; N = 50\\; (\\tau \\approx 0.2513)$",  3.2),
        (axes[0, 1], "T4pi",  100,  "$T = 4\\pi,\\; N = 100\\; (\\tau \\approx 0.1257)$", 2.4),
        (axes[1, 0], "T4pi",  400,  "$T = 4\\pi,\\; N = 400\\; (\\tau \\approx 0.0314)$", 1.5),
        (axes[1, 1], "T40pi", 2000, "Long-time: $T = 40\\pi,\\; N = 2000\\; (\\tau \\approx 0.0628)$", 2.5),
    ]

    for ax, T_tag, N, title, lim in panels:
        ax.plot(np.cos(theta), -np.sin(theta), "k:", linewidth=1.6, label="Exact (unit circle)")
        for code, label, color, ls in methods:
            d = load(f"{code}_{T_tag}_N{N}")
            ax.plot(d[:, 1], d[:, 2], linestyle=ls, color=color, linewidth=1.3, label=label)
        ax.plot([1.0], [0.0], "ko", markersize=5, label="Start (1, 0)")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Position $y_0$")
        ax.set_ylabel("Velocity $y_1$")
        ax.set_title(title)
        ax.grid(True, alpha=0.35)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("Mass-Spring Phase Space Portraits Across Methods and Time-Steps", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "comparison_phase_portraits.png"), dpi=160)
    plt.close(fig)

    # 3. Energy evolution (T = 40*pi, N = 2000) & Error vs tau (T = 4*pi)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for code, label, color, ls in methods:
        d = load(f"{code}_T40pi_N2000")
        energy_ratio = d[:, 1] ** 2 + d[:, 2] ** 2  # E(t)/E(0) since E(0) = 0.5
        ax1.semilogy(d[:, 0], energy_ratio, linestyle=ls, color=color, linewidth=1.6, label=label)
    ax1.axhline(1.0, color="k", linestyle=":", linewidth=1.4, label="Exact $E(t)/E(0) = 1$")
    ax1.set_xlabel("Time $t$")
    ax1.set_ylabel("Normalized Mechanical Energy $E(t) / E(0)$ (log scale)")
    ax1.set_title("Energy Drift Over 20 Periods ($T = 40\\pi,\\; N = 2000$)")
    ax1.grid(True, which="both", alpha=0.35)
    ax1.legend(fontsize=9)

    Ns = [50, 100, 400, 2000]
    taus = [4 * np.pi / n for n in Ns]
    for code, label, color, ls in methods:
        errs = []
        for n in Ns:
            d = load(f"{code}_T4pi_N{n}")
            # Exact at T = 4*pi is (1, 0)
            err = np.hypot(d[-1, 1] - 1.0, d[-1, 2] - 0.0)
            errs.append(err)
        ax2.loglog(taus, errs, marker="o", linestyle=ls, color=color, linewidth=1.6, label=label)

    tau_arr = np.array(taus)
    ax2.loglog(tau_arr, 6.0 * tau_arr, "k--", alpha=0.5, linewidth=1.1, label="Slope 1 ($\\mathcal{O}(\\tau)$)")
    ax2.loglog(tau_arr, 2.0 * tau_arr ** 2, "k-.", alpha=0.5, linewidth=1.1, label="Slope 2 ($\\mathcal{O}(\\tau^2)$)")
    ax2.set_xlabel("Step size $\\tau = T / N$")
    ax2.set_ylabel("Final State Error $\\|y_N - y(T)\\|_2$")
    ax2.set_title("Error vs. Step Size at $T = 4\\pi$")
    ax2.grid(True, which="both", alpha=0.35)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "comparison_energy_and_error.png"), dpi=160)
    plt.close(fig)
    plot_convergence(out_dir)
    print("Saved comparison plots to", out_dir)


if __name__ == "__main__":
    main()
