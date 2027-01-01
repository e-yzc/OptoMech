"""Compare linear and circular analyzer measurements versus objective NA and pupil fill."""

import argparse
from math import pi, sqrt
from pathlib import Path

import yaml
from matplotlib.figure import Figure

from optomech import SceneError, extinction, scene_from_dict


def bench(name, na, fill, rays, offset, defocus):
    data = yaml.safe_load(Path(__file__).with_name(f"jones_{name}.yaml").read_text())
    src = data["sources"][0]
    src["rays"] = rays
    elements = {e["name"]: e for e in data["elements"]}
    # Keep the two fibre relays fixed. Specify the objective pupil radius
    # from the nominal Gaussian fill and f from the marginal ray in air.
    lam = src["wavelength_nm"] * 1e-6
    waist = src["waist_diameter"] / 2
    beam = lam * elements["collimator"]["focal_length"] / (pi * waist)
    radius = beam / fill
    f = radius * sqrt(1 - na**2) / na
    elements["objective"].update(diameter=2 * radius, focal_length=f, housing_diameter=10)
    rayleigh = lam * (f / beam)**2 / pi
    elements["sample"]["position"][0] = elements["objective"]["position"][0] + f + defocus * rayleigh
    elements["output"]["position"][2] += offset * elements["output"]["mode_field_diameter"] / 2
    return scene_from_dict(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--rays", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--offset", type=float, default=0, help="receiver displacement in mode radii")
    parser.add_argument("--defocus", type=float, default=0, help="mirror displacement in nominal Rayleigh ranges")
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    angles = [0.05, 0.1, 0.25, 0.4, 0.6, 0.8]
    fig = Figure(figsize=(11, 7), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    for col, (name, label) in enumerate([("confocal", "Linear"), ("circular", "Circular")]):
        axes[0, col].set_title(label)
        axes[1, col].set_xlabel("Objective NA in air")
        for fill in (0.5, 0.8, 1.0, 1.5):
            readings = []
            for na in angles:
                scene = bench(name, na, fill, args.rays, args.offset, args.defocus)
                try:
                    result = extinction(scene, "input", "analyzer", "pupil", "output", width_mm=10,
                                        samples=args.samples, refine=args.refine)
                except SceneError as exc:
                    print(label, fill, na, exc)
                    readings.append({})
                    continue
                readings.append(result)
                print(label, fill, na, result["fiber_db"], result["reciprocal_fiber_db"], result["diagnostics"])
            for row, key in enumerate(("fiber_db", "enhancement_db")):
                ax = axes[row, col]
                values = [r.get(key) for r in readings]
                line, = ax.plot(angles, values, label=f"w/R = {fill:g}", marker="o", fillstyle="none")
                for na, value, result in zip(angles, values, readings):
                    if result.get("converged"):
                        ax.plot(na, value, "o", color=line.get_color())
    axes[0, 0].legend(ncol=2, fontsize=9)
    axes[0, 0].set_ylabel("Fibre extinction (dB)")
    axes[1, 0].set_ylabel("Enhancement (dB)")
    fig.suptitle("Reflected beam at 780 nm   ·   Only filled points passed refinement")
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
