"""Plot the return pupil of jones_confocal.yaml before the analyzer."""

import argparse
from pathlib import Path

import numpy as np

from optomech import load_scene
from optomech.analysis.jones import jones_pupil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output figure, e.g. pupil.png")
    parser.add_argument("--circular", action="store_true", help="Use the R,L basis instead of H,V")
    args = parser.parse_args()

    scene = load_scene(Path(__file__).with_name("jones_confocal.yaml"))
    pupil = jones_pupil(scene, "input", "return")
    if not pupil.valid.any():
        raise ValueError("No rays reached the return pupil")
    x, y = pupil.xy_mm[pupil.valid].T
    matrix = (pupil.circular() if args.circular else pupil.matrix)[pupil.valid]
    labels = "RL" if args.circular else "HV"

    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 7), layout="constrained")
    axes = fig.subplots(2, 4, sharex=True, sharey=True)
    fig.suptitle(f"Return pupil before the analyzer   ·   {pupil.wavelength_nm:g} nm   ·   output ← input")
    for column, (i, j) in enumerate(np.ndindex(2, 2)):
        axes[0, column].set_title(f"{labels[i]} ← {labels[j]}")
        values = matrix[:, i, j]
        for row, component in enumerate((values.real, values.imag)):
            ax = axes[row, column]
            ax.set_aspect("equal")
            # Vary the scale by panel to resolve weak conversion. Do not magnify roundoff.
            limit = max(float(np.max(np.abs(component))), 1e-12)
            artist = ax.scatter(x, y, c=component, s=18, linewidths=0, cmap="RdBu_r",
                                vmin=-limit, vmax=limit)
            bar = fig.colorbar(artist, ax=ax, orientation="horizontal", shrink=0.85,
                               ticks=[-limit, 0, limit], format="%.2g")
            bar.ax.tick_params(labelsize=9)
    axes[0, 0].set_ylabel("Real part   ·   y (mm)")
    axes[1, 0].set_ylabel("Imaginary part   ·   y (mm)")
    fig.supxlabel("Return monitor x (mm)")
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
