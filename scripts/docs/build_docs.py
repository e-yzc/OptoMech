# /// script
# requires-python = ">=3.12"
# dependencies = ["markdown==3.9"]
# ///
"""Build and check the public site with uv run --locked scripts/docs/build_docs.py."""

import json
import os
import subprocess
from html import escape
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import markdown

ROOT = Path(__file__).resolve().parents[2]
CONTENT = ROOT / "docs/site"
BASE = "https://e-yzc.github.io/OptoMech/"
# Public proof of ownership for IndexNow submissions scoped to this Pages project.
INDEXNOW_KEY = "13b9c7755cf679372338e81327bc7423"
REPO = "https://github.com/e-yzc/OptoMech"
# Two experiments use the same bench. Trace each source once and keep its filename.
SCENES = {
    "clipped_beam": Path("clipped_beam.yaml"),
    "beam_expander": Path("beam_expander.yaml"),
    "fiber_to_fiber": Path("fiber_to_fiber.yaml"),
    "michelson": Path("michelson.yaml"),
    "cad_bom": Path("beam_expander.yaml"),
    "confocal_spectrometer": Path("showcase/confocal_spectrometer.yaml"),
}
TRIPLET = Path("showcase/cooke_triplet.yaml")
DOWNLOADS = {**SCENES, "triplet": TRIPLET}
EXPERIMENTS = tuple(DOWNLOADS)
SECTIONS = {
    "Guide": ("index",),
    "Bench Builder": ("bench", "bench_analysis", "bench_optimize"),
    "Lens Design": ("lens", "lens_analysis", "lens_optimize"),
    "CLI and Python": ("workflows", "python", "sequential", "agents"),
    "Experiments": EXPERIMENTS,
    "Reference": ("validation",),
}
LABELS = {
    "index": "Getting started",
    "bench": "Layout and hardware",
    "bench_analysis": "Beam measurements",
    "bench_optimize": "Alignment and tolerances",
    "lens": "Prescription editor",
    "lens_analysis": "Image analysis",
    "lens_optimize": "Lens optimization",
    "workflows": "Bench commands",
    "python": "Bench API",
    "sequential": "Sequential lenses",
    "triplet": "Cooke triplet",
    "agents": "Working with agents",
    "clipped_beam": "Beam clipping",
    "beam_expander": "Mirror tilt",
    "fiber_to_fiber": "Fibre coupling",
    "michelson": "Michelson interferometer",
    "cad_bom": "Parts list and STEP",
    "confocal_spectrometer": "Confocal spectrometer",
    "validation": "Numerical validation",
}
DESCRIPTIONS = {
    "bench": "Place components, align beams and fit mounts on an optical table in Bench Builder.",
    "bench_analysis": "Read detector power and beam profiles, add monitors and measure distances on a 3D bench.",
    "bench_optimize": "Focus a camera, set travel limits and check alignment sensitivity to assembly errors.",
    "lens": "Enter a singlet in Lens Design and set the pupil, wavelengths, fields and apertures.",
    "lens_analysis": "Check rays, compare focus planes and inspect diffraction in Lens Design.",
    "lens_optimize": "Set variables, bounds and merit operands, then test temperature and manufacturing errors.",
    "workflows": "Trace, align and check an optical bench with the OptoMech command line.",
    "python": "Reuse a prepared bench in Python and compare placements, acceptance rules and temperatures.",
    "sequential": "Trace and optimize ordered lenses with the command line and Python API.",
    "triplet": "Compare the paraxial focus of a Cooke triplet with the best image plane for nine ray bundles.",
    "index": (
        "OptoMech documentation for Bench Builder, Lens Design, the CLI and the Python API. "
        "Trace beams in 3D, optimize alignment and check optomechanical clearances."
    ),
    "agents": (
        "Connect an AI agent to the OptoMech MCP server or use the command line. "
        "Verify detector power and hardware losses against the beam clipping example."
    ),
    "clipped_beam": (
        "A 26 mm beam clears the mirror but hits its post. "
        "Calculate how much light the Thorlabs LMR1/M lens mount and TR75/M post block."
    ),
    "beam_expander": (
        "In this beam expander layout, a 0.1° mirror tilt shifts each spot by 0.698 mm. "
        "Compare centroid changes in the transmitted and reflected sensor coordinates."
    ),
    "fiber_to_fiber": (
        "Optimize the position of a single-mode fibre at 780 nm with both aspheres fixed. "
        "Compare the paraxial coupling estimate with the traced field."
    ),
    "michelson": (
        "A 158 nm mirror displacement minimizes camera port power in a 633 nm Michelson interferometer. "
        "Compare wave.port_power with the sum of the ray powers."
    ),
    "cad_bom": (
        "Export an optical bench as a STEP assembly and compare it with the bill of materials. "
        "Identify the four additional bodies in the two-camera beam expander."
    ),
    "confocal_spectrometer": (
        "Trace five emission lines through a confocal pinhole and a diffraction grating. "
        "Check the simulated sensor positions against the grating equation."
    ),
    "validation": (
        "Check beam clipping, Gaussian focus and Michelson fringes against analytical references. "
        "Compare ray tracing in OptoMech and Optiland for 13 lens systems."
    ),
}
FIGURES = {
    "clipped_beam": "Beam path past the lens mount and mirror post",
    "beam_expander": "Beam expander and the two camera paths",
    "fiber_to_fiber": "Fibre ends and the pair of aspheric lenses",
    "michelson": "Michelson interferometer with equal arms",
    "cad_bom": "Camera and support components on the beam expander bench",
    "confocal_spectrometer": "Five spectral lines on the detector, with 637 nm near the centre",
}


def contents(current):
    def link(name):
        active = ' aria-current="page"' if name == current else ""
        number = f"<span>{EXPERIMENTS.index(name) + 1:02d}</span>" if name in EXPERIMENTS else ""
        return f'<a href="{name}.html"{active}>{number}{LABELS[name]}</a>'

    groups = "".join(
        f"<h2>{heading}</h2>" + "".join(link(name) for name in names)
        for heading, names in SECTIONS.items()
    )
    return f"""<nav aria-label="Documentation"><a href="download/index.html">Download OptoMech ↓</a>
<a href="{REPO}">GitHub repository ↗</a>{groups}
<a href="{REPO}/blob/main/optomech/scene/SCENE.md">Scene format ↗</a>
<a href="{REPO}/blob/main/docs/reference/commands.md">CLI reference ↗</a>
<a href="{REPO}/blob/main/docs/validation/known-limits.md">Model limits ↗</a>
<a href="{REPO}/blob/main/docs/validation/known-issues.md">Known issues ↗</a></nav>"""


def diagram(name):
    figure = ET.Element("figure")
    image = name + ".svg"
    caption = FIGURES[name]
    full_size = ET.SubElement(figure, "a", href=image, title="Open full-size diagram")
    ET.SubElement(full_size, "img", src=image, alt=caption)
    legend = ET.SubElement(figure, "figcaption")
    ET.SubElement(legend, "span").text = (
        "Line centroids on the sensor" if name == "confocal_spectrometer" else "Schematic, not to scale"
    )
    ET.SubElement(legend, "a", href=SCENES[name].stem + ".png").text = "Traced top and side views ↗"
    return figure


def trace(source, directory):
    scene = source.name
    copyfile(ROOT / "examples" / source, directory / scene)
    args = ["sequential", scene] if source == TRIPLET else ["trace", scene, "--png", source.stem + ".png"]
    result = subprocess.check_output(
        ["uv", "run", "--project", str(ROOT), "--locked", "optomech", *args],
        cwd=directory,
        env={key: val for key, val in os.environ.items() if key != "VIRTUAL_ENV"},
    )
    report = json.loads(result)
    if source == TRIPLET:
        if len(report["fields"]) != 3 or report["stop_surface"] != 4:
            raise ValueError(f"Unexpected prescription in {scene}")
    elif not report["detectors"]:
        raise ValueError(f"{scene} has no detector readings")


def render(source, directory):
    body = markdown.markdown(source.read_text(), extensions=["fenced_code", "tables", "toc"])
    # Keep article-specific screenshots separate from the shared README images.
    article = ET.fromstring(f"<article>{body}</article>")
    for image in article.iter("img"):
        src = image.get("src", "")
        if src.startswith("figures/") and src.endswith(".png"):
            (directory / "figures").mkdir(exist_ok=True)
            copyfile(CONTENT / src, directory / src)
        elif src.startswith("../../examples/showcase/images/"):
            filename = Path(src).name
            copyfile(ROOT / "examples/showcase/images" / filename, directory / filename)
            image.set("src", filename)
            for link in article.iter("a"):
                if link.get("href") == src:
                    link.set("href", filename)
    title = article.findtext("h1")
    if not title:
        raise ValueError(f"Missing heading in {source}")
    if "OptoMech" not in title:
        title += " · OptoMech"
    if source.name == "validation.md":
        for link in article.iter("a"):
            href = urlsplit(link.get("href", ""))
            if href.scheme or not href.path:
                continue
            target = (source.parent / href.path).resolve()
            if not target.exists():
                raise FileNotFoundError(target)
            kind = "tree" if target.is_dir() else "blob"
            link.set(
                "href",
                f"{REPO}/{kind}/main/{target.relative_to(ROOT)}" + (f"#{href.fragment}" if href.fragment else ""),
            )
    else:
        for link in article.iter("a"):
            href = urlsplit(link.get("href", ""))
            if not href.scheme and href.path.endswith(".md"):
                link.set("href", href._replace(path=Path(href.path).with_suffix(".html").name).geturl())
    name = source.stem
    section = LABELS[name]
    verification = ""
    download = ""
    if name in EXPERIMENTS:
        section = f"Experiment {EXPERIMENTS.index(name) + 1:02d}"
        filename = DOWNLOADS[name].name
        download = f"""<a href="{filename}" download="{filename}" title="{filename}">
<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" fill="none"
stroke="currentColor" stroke-width="1.5"><path d="M8 1v9m-4-4 4 4 4-4M2 10v4h12v-4"/></svg>Download YAML</a>"""
        source_url = f"{REPO}/blob/main/examples/{DOWNLOADS[name].as_posix()}"
        if not any(link.get("href") == source_url for link in article.iter("a")):
            download = (f'<div class="example-links"><a href="{source_url}">View example on GitHub ↗</a>'
                        f'{download}</div>')
        if name in SCENES:
            article.insert(2, diagram(name))
    elif name == "index":
        verification = '<meta name="google-site-verification" content="6rvDYBJuP4zRvFrD0nfpLnHlzhnnv-oigxqsnyZKy0A"/>'
    headings = article.findall("h2")
    if len(headings) >= 4 and name not in EXPERIMENTS and name != "index":
        links = ET.Element("ul", {"class": "topics", "aria-label": "On this page"})
        for heading in headings:
            item = ET.SubElement(links, "li")
            ET.SubElement(item, "a", href="#" + heading.attrib["id"]).text = "".join(heading.itertext())
        article.insert(list(article).index(headings[0]), links)
    for table in article.findall("table"):
        container = ET.Element("div", {"class": "table-scroll"})
        article.insert(list(article).index(table), container)
        article.remove(table)
        container.append(table)
    path = "" if source.stem == "index" else source.stem + ".html"
    html = f"""<html lang="en"><head>
<meta charset="utf-8"/>
{verification}
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{escape(title)}</title>
<meta name="description" content="{escape(DESCRIPTIONS[name])}"/>
<link rel="canonical" href="{BASE}{path}"/>
<link rel="sitemap" type="application/xml" href="{BASE}sitemap.xml"/>
<link rel="icon" href="optic.svg" type="image/svg+xml"/>
<link rel="stylesheet" href="style.css"/>
</head><body>
<a class="skip" href="#content">Skip to content</a>
<div class="frame layout">
<aside><div class="sidebar">
<a class="brand" href="index.html"><img src="optic.svg" width="37" height="37" alt=""/>OptoMech</a>
{contents(name)}<details><summary>Contents</summary>{contents(name)}</details>
</div></aside>
<main id="content">
<div class="section"><span>{section}</span>{download}</div>
{ET.tostring(article, encoding="unicode")}
</main></div>
</body></html>"""
    (directory / (path or "index.html")).write_text("<!doctype html>\n" + html)
    return path, ET.fromstring(html)


def build(directory):
    (directory / f"{INDEXNOW_KEY}.txt").write_text(INDEXNOW_KEY, encoding="utf-8")
    copyfile(CONTENT / "style.css", directory / "style.css")
    copyfile(CONTENT / "optic.svg", directory / "optic.svg")
    (directory / "download").mkdir(exist_ok=True)
    copyfile(CONTENT / "download.html", directory / "download/index.html")
    # Only the portable skill and its example belong in the download.
    with ZipFile(directory / "optomech-skill.zip", "w", compression=ZIP_DEFLATED) as archive:
        for path in ("SKILL.md", "agents/openai.yaml", "assets/clipped_beam.yaml"):
            archive.write(ROOT / "skills/optomech" / path, f"optomech/{path}")
        archive.write(ROOT / "LICENSE", "optomech/LICENSE")
    for name in SCENES:
        copyfile(CONTENT / "figures" / f"{name}.svg", directory / f"{name}.svg")
    for scene in dict.fromkeys(DOWNLOADS.values()):
        trace(scene, directory)
    sources = [CONTENT / f"{name}.md" for name in LABELS if name != "validation"]
    pages = dict(render(source, directory) for source in [*sources, ROOT / "docs/validation/validation.md"])
    sitemap = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    ET.SubElement(ET.SubElement(sitemap, "url"), "loc").text = BASE + "download/"
    for page, tree in pages.items():
        ET.SubElement(ET.SubElement(sitemap, "url"), "loc").text = BASE + page
        for item in tree.iter():
            href = item.get("href") or item.get("src")
            if not href or urlsplit(href).scheme:
                continue
            path, _, anchor = href.partition("#")
            target = directory / (path or page)
            if not target.exists() or (
                anchor and pages["" if path == "index.html" else path or page].find(f".//*[@id='{anchor}']") is None
            ):
                raise ValueError(f"Broken link in {page}: {href}")
    ET.ElementTree(sitemap).write(directory / "sitemap.xml", encoding="UTF-8", xml_declaration=True)


if __name__ == "__main__":
    output = ROOT / "build/site"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        stage = Path(temp)
        build(stage)
        copytree(stage, output, dirs_exist_ok=True)
    print(f"Site verified at {output}")
