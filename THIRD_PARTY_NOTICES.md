# OptoMech licenses and sources

The MIT license in LICENSE covers OptoMech's own software. Third-party
software, data and vendor assets retain their respective terms. Product
names identify compatible components. Inclusion does not imply endorsement
or permission to redistribute vendor files.

## CAD editions

These editions use Open CASCADE Technology (OCCT), copyright OPEN CASCADE
SAS, under GNU LGPL 2.1 with the Open CASCADE exception 1.0. The CadQuery
OCP bindings and build123d use Apache 2.0. OptoMech narrows build123d's
imports in packaged editions. The CAD CLI also redirects its pretty
printer import and limits HCIPy imports to the required modules.

Open **Licenses** on the desktop workspace or read the CAD CLI's
`runtime/.../site-packages/cadquery_ocp_novtk-*.dist-info/licenses/`.
BUILD-MANIFEST.txt identifies the build and patches. CORRESPONDING-SOURCE.txt
and THIRD-PARTY-NOTICES.txt identify the sources and dependencies, including
LibRaw where present. Obtain the matching CAD source ZIP alongside the
release for your platform. Keep these materials with redistributed binaries.

You may modify the LGPL libraries and reverse engineer for debugging those
changes. To use a compatible replacement, work on a private copy of the
extracted CAD CLI. Replace the corresponding shared library in the runtime,
preserving its filename, architecture, dependencies and ABI. On macOS sign
your replacement locally if required. Run `optomech trace scene.yaml --cad`
to test it. For a frozen viewer, rebuild from the matching OptoMech revision
with the modified libraries in the build environment using
`uv run --locked --with pyinstaller==6.22.3 scripts/build_portable.py`.
Run that build directly to avoid launcher updates replacing your changes.

## Optics and browser editions

Optiland's Buchdahl coefficients and dispersion implementation are credited
to Kramer Harrison (MIT). Native builds use pocketfft (BSD) and LibYAML
(MIT). Python extensions use nanobind (BSD). The viewer includes Three.js
(MIT). License texts accompany the applicable distributions.

The offline workspace includes Pyodide (MPL 2.0). Its source is available at
https://github.com/pyodide/pyodide/tree/314.0.7 . The workspace's Licenses
download includes the runtime notices and versioned source links.

The materials database uses refractiveindex.info data (CC0 1.0).
See https://github.com/polyanskiy/refractiveindex.info-database and the
individual source references in materials.yaml.
