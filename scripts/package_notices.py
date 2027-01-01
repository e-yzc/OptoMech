"""Assemble the downloadable license text before freezing or trimming the runtime."""

from importlib.metadata import distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAD_FILES = (
    "BUILD-MANIFEST.txt", "CORRESPONDING-SOURCE.txt", "THIRD-PARTY-NOTICES.txt",
    "OpenCASCADE-OCCT/LICENSE_LGPL_21.txt", "OpenCASCADE-OCCT/OCCT_LGPL_EXCEPTION.txt",
)


def write_notices(target: Path, *, cad: bool, site: Path | None = None) -> None:
    files = ["THIRD_PARTY_NOTICES.md", "LICENSE", "native/LICENSE.buchdahl", "native/LICENSE.nanobind",
             "native/LICENSE.pocketfft", "native/vendor/yaml/License", "optomech/view/static/three/LICENSE"]
    sections = [(ROOT / name).read_text(encoding="utf8") for name in files]
    # The CLI has an isolated site directory. For the frozen viewer follow only
    # runtime requirements, never arbitrary packages in the developer environment.
    if site:
        packages = list(distributions(path=[str(site)]))
    else:
        from importlib.metadata import distribution

        from packaging.requirements import Requirement
        from packaging.utils import canonicalize_name

        packages = []
        todo = ["numpy", "matplotlib", "PyYAML", *(["build123d"] if cad else [])]
        seen = set()
        while todo:
            name = canonicalize_name(todo.pop())
            if name in seen:
                continue
            seen.add(name)
            package = distribution(name)
            packages.append(package)
            for spec in package.requires or ():
                requirement = Requirement(spec)
                if not requirement.marker or requirement.marker.evaluate():
                    todo.append(requirement.name)

    found = set()
    for package in sorted(packages, key=lambda p: p.name.lower()):
        for path in package.files or ():
            if not path.parts[0].endswith(".dist-info"):
                continue
            if path.parts[1] != "licenses" and not path.name.lower().startswith(("license", "notice", "copying")):
                continue
            if path.parts[0].startswith("cadquery_ocp_novtk-"):
                found.add("/".join(path.parts[2:]))
            sections.append(f"--- {path} ---\n" + path.read_binary().decode("utf8", errors="replace"))
    if cad and (missing := set(CAD_FILES) - found):
        raise RuntimeError(f"Missing Open CASCADE notices: {sorted(missing)}")
    target.write_text("\n\n".join(sections), encoding="utf8")
