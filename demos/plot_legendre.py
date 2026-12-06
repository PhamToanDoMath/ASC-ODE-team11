import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Plot the output of demo_legendre.")
    parser.add_argument("data_file", type=Path)
    args = parser.parse_args()
    data = np.loadtxt(args.data_file)

    figure, (values, slopes) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for degree in range(6):
        values.plot(data[:, 0], data[:, degree + 1], label=f"$P_{degree}$")
        slopes.plot(data[:, 0], data[:, degree + 7], label=f"$P_{degree}'$")

    values.set(title="Legendre polynomials", ylabel="Value")
    slopes.set(title="Derivatives calculated with AutoDiff", xlabel="x", ylabel="Slope")
    for panel in (values, slopes):
        panel.set_xlim(-1, 1)
        panel.grid(alpha=0.25)
        panel.legend(loc="center left", bbox_to_anchor=(1, 0.5))

    figure.tight_layout()
    output = Path(__file__).resolve().parents[1] / "docs" / "pictures" / "legendre.png"
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
