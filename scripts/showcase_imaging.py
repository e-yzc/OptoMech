"""Render the README figure with uv run --extra design python scripts/showcase_imaging.py."""

from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from optomech.scene import load_prescription
from optomech.sequential.imaging import analyze_image

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def main():
    spec = load_prescription(EXAMPLES / "sequential/singlet.yaml")
    rows = analyze_image(spec)["wavelengths"]
    gold = rows[1]
    bg, white, gray = "#0d1014", "#f1f5fb", "#b9c5d3"
    fig = Figure(figsize=(12, 5.4), facecolor=bg)
    spot = fig.add_axes([0.035, 0.1, 0.35, 0.778])
    chart = fig.add_axes([0.50, 0.19, 0.46, 0.66], facecolor=bg)

    # The on-axis PSF is rotationally symmetric. Show the faint rings on a log scale.
    x = np.linspace(-20, 20, 841)
    intensity = np.interp(np.hypot(x[:, None], x), gold["radius_um"], gold["psf"])
    spot.imshow(intensity / intensity.max(), norm=LogNorm(1e-3, 1), cmap="inferno",
                extent=(-20, 20, -20, 20), origin="lower")
    spot.set_axis_off()
    spot.plot([-17, -7], [-17, -17], lw=2, color=white, solid_capstyle="butt")
    spot.text(-12, -15.6, "10 µm", color=white, ha="center", fontsize=12)
    spot.text(17, -17, "log intensity", ha="right", color=gray, fontsize=12)
    spot.set_title(f"Point spread function at {gold['wavelength_nm']:.0f} nm",
                   color=white, fontsize=17, pad=13)

    for row, color in zip(rows, ["#55bcff", "#ffce58", "#ff736c"], strict=True):
        chart.plot(row["frequency_lp_mm"], row["mtf"], lw=2.6, color=color,
                   label=f"{row['wavelength_nm']:.0f} nm")
    chart.set_title("Modulation transfer function", color=white, fontsize=17, pad=24)
    chart.set_xlabel("Spatial frequency (line pairs/mm)", fontsize=14, color=gray, labelpad=10)
    chart.set_ylabel("Contrast transfer", fontsize=14, color=gray, labelpad=8)
    chart.set(xlim=(0, 260), ylim=(0, 1), yticks=np.linspace(0, 1, 6))
    chart.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    chart.spines[:].set_visible(False)
    chart.tick_params(colors=gray, length=0, labelsize=12, pad=8)
    chart.grid(color="#29323e")
    chart.legend(frameon=False, labelcolor=white, fontsize=13)
    fig.savefig(EXAMPLES / "showcase/images/singlet_imaging.png", dpi=200)


if __name__ == "__main__":
    main()
