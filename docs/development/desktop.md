# Native desktop app

The [download page](../site/download.html) offers the published HTML editor and
individual source builds. Run `uv run build_dist.py desktop` for the full desktop
app or `uv run build_dist.py desktop-lite` for the optics-only app. These packages
run directly. On Windows the builder needs the .NET SDK and .NET Framework 4.8
targeting pack.

## Desktop window

The workspace runs in its own window using WebKit on macOS,
WebView2 on Windows or WebKitGTK 4.1 on Linux. Linux uses the system
`/usr/bin/python3` with PyGObject and GTK 3. If the webview or WebGL 2 is
unavailable, the workspace opens in your default browser.

Pass `--browser` to the packaged executable to use your browser directly.
Use `--no-browser` to run the server without opening a window. The CLI and
standalone HTML editions still use the browser. Designs on disk are shared.
Browser preferences and local storage are separate from the desktop window.

On macOS, double-click the running app or choose **Open OptoMech** from the
crosshair menu to bring the window forward. **Open in Browser** opens the same
server in your browser. Save changes in all windows before closing the desktop
window or choosing **Quit OptoMech**. Both stop the server for all tabs.
The CAD and optics-only editions each run their own server.

## Bundled CAD

The portable build includes OpenCascade, STEP import and export, solid
collision checks and model previews. It stages a private copy of build123d
and omits the eager imports for 2D export, DXF import, 3MF meshing and
STL primitive detection. The installed build123d package stays unchanged.
IPython supplies the pretty-printer used by CAD shapes, and Matplotlib
renders beam PNGs.

When updating build123d, check `UNUSED_CAD_IMPORTS` in
[`build_portable.py`](../../scripts/packaging/desktop/build_portable.py) against the new package
entry point. The builder stops if an expected import or export changes.
The [packaging tests](../../tests/view/test_portable_native.py) round-trip
a solid through STEP with the omitted dependencies blocked.

## Optics-only viewer

CAD is optional at build time. The default command keeps the solid modeller
in the app. To build a second viewer without it, run

```sh
uv run --locked --with pyinstaller==6.22.3 scripts/packaging/desktop/build_portable.py --without-cad
```

On macOS the second app and its ZIP go in `dist/optics/`. The separate
build ID prevents a running viewer of the other edition from opening in
its place. Both editions use the same design files. The optics-only app
retains schematic editing, optical tracing, detector reports and simplified
hardware geometry. It hides solid previews and vendor mesh controls. Collision
reports use approximate boxes and cylinders. Open the same design in the
CAD edition to check solid clearances.
