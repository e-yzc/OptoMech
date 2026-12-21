"""Choose a common detector plane for two fields, with an optional blur limit."""
from math import sqrt
from pathlib import Path

from optomech import optimize_design, prepare_scene


def pooled_rms(trial):
    spots = trial.hits("camera").grouped("uniform", group_by="source")
    if not spots or any(s.coverage < 1 or s.rms_radius_mm is None for s in spots):
        return None
    # Subtract each field's own centroid before combining the squared radii.
    total = sum(s.valid_count for s in spots)
    return sqrt(sum(s.valid_count * s.rms_radius_mm**2 for s in spots) / total)


def main():
    design = prepare_scene(Path(__file__).with_name("worst_field.yaml"), history=False)
    limit = dict(at="camera", measure="rms_radius_mm", group_by="source", weighting="uniform", max=0.23)
    for label, constraints in [("Free", []), ("Limited", [limit])]:
        fit = optimize_design(design, {"camera.z": (7, 13)}, pooled_rms,
                              constraints=constraints, tolerance=1e-7)
        if not (fit["converged"] and fit["valid"] and fit["feasible"]):
            raise RuntimeError(fit)
        trial = design.evaluate(fit["params"])
        spots = trial.hits("camera").grouped("uniform", group_by="source")
        worst = max(s.rms_radius_mm for s in spots)
        print(f"{label}  z = {fit['params']['camera.z']:.4f} mm  "
              f"pooled = {fit['objective']:.5f} mm  worst = {worst:.5f} mm")


if __name__ == "__main__":
    main()
