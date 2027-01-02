# Native launcher

The [download page](site/download.html) offers the published HTML editor and
individual source builds. Run `uv run build_dist.py desktop` for the full desktop
app or `uv run build_dist.py desktop-lite` for the optics-only app. These packages
run directly. On Windows the builder needs the .NET SDK and .NET Framework 4.8
targeting pack.

## Optional download launcher

The separate bootstrap launcher is for release packaging and local rehearsals.
The rest of this section describes its behavior when a runtime is hosted.

Each small launcher contains its runtime URL and SHA-256 digest. On first use it
downloads the packaged native viewer, verifies it before extraction or execution
and atomically installs it in `~/.optomech/runtimes/<digest>`. That directory is
long-lived. Removing it requires a fresh download. Designs remain in `~/OptoMech`.

## First trace

The viewer ships with compiled C++ CPU kernels. Opening Home requires no
warmup trace or local compilation. Older versions may have left a cache
in `~/.optomech/jit`. The viewer leaves those files untouched.

The editor becomes available after the full optical trace. The status bar
shows **Checking collisions…** while the server checks solid models for that
saved version. You can keep editing or save again. Results from superseded
versions are discarded. A pending or failed check leaves clearance unknown.
Draft previews still use approximate geometry. The CLI and default scene API
continue to wait for the collision report.

## Automatic updates

Once installed, the launcher opens the cached viewer immediately. It checks for
a newer build in the background on launch, every six hours while running and
after 15 minutes if a check failed. It sends no designs to the release server.
The launcher checks an Ed25519 signature, the platform and the increasing release
sequence, then verifies the SHA-256 digest of the downloaded runtime. It installs
the complete GUI, engine and CAD bundle together in a separate directory.

## Desktop window

The first download shows progress in a browser tab. You can close that tab once
OptoMech opens. The workspace runs in its own window using WebKit on macOS,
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

## Restarting after an update

When **Update ready** appears, save edits, choose **Quit OptoMech** and reopen
the same launcher. Closing a browser tab alone leaves the server running. No
update interrupts the active workspace. Quitting during a download cancels it.
Offline launches use the latest staged copy. If a new build fails to start
within the first 30 seconds, a normal double-click launch tries earlier copies.
Each version occupies additional disk space. The launcher retains older builds
for recovery. Vendor STEP models that were never cached remain unavailable offline.
The bundled CAD engine can still generate catalog models.

## Bundled CAD

The portable build includes OpenCascade, STEP import and export, solid
collision checks and model previews. It stages a private copy of build123d
and omits the eager imports for 2D export, DXF import, 3MF meshing and
STL primitive detection. The installed build123d package stays unchanged.
IPython supplies the pretty-printer used by CAD shapes, and Matplotlib
renders beam PNGs.

When updating build123d, check `UNUSED_CAD_IMPORTS` in
[`build_portable.py`](../scripts/build_portable.py) against the new package
entry point. The builder stops if an expected import or export changes.
The [packaging tests](../tests/view/test_portable_native.py) round-trip
a solid through STEP with the omitted dependencies blocked.

## Optics-only viewer

CAD is optional at build time. The default command keeps the solid modeller
in the app. To build a second viewer without it, run

```sh
uv run --locked --with pyinstaller==6.22.3 scripts/build_portable.py --without-cad
```

On macOS the second app and its ZIP go in `dist/optics/`. The separate
build ID prevents a running viewer of the other edition from opening in
its place. Both editions use the same design files. The optics-only app
retains schematic editing, optical tracing, detector reports and simplified
hardware geometry. It hides solid previews and vendor mesh controls. Collision
reports use approximate boxes and cylinders. Open the same design in the
CAD edition to check solid clearances.

For a local comparison, run
`uv run benchmarks/native/portable.py dist/OptoMech.app dist/optics/OptoMech.app`.
The benchmark checks the detector reports for equality and verifies the
collision mode for each build. Collision timings cover different geometry.

## Local release rehearsal

Run these commands on the target platform from the repository root. They use uv
for build tools, including the Go compiler. End users need none of these tools.

```sh
uv run --locked scripts/build_docs.py
uv run --locked --with pyinstaller==6.22.3 scripts/build_portable.py
uv run --locked --with go-bin python scripts/build_bootstrap.py --test
uv run --locked --with go-bin python scripts/build_bootstrap.py --local
```

The test uses a temporary home, workspace and loopback download server. It verifies
a trace, camera power, CAD mesh and shutdown, stops the download server and repeats
the same checks offline. On macOS it also serves a second signed archive and removes
the original runtime from the temporary cache before restarting. The preview serves only the current platform at
[the local download page](http://127.0.0.1:8896/download/). Keep the preview running
until the first installation finishes. Its launcher points to this computer only.
To offer another local build, rebuild the runtime and restart the preview on the
same port. Keep the local signing key in `.cache/launcher/preview.key` private.
Deleting it creates a new channel that existing preview launchers will not trust.

## Release workflow

The **Native viewer launchers** workflow runs manually. The default run creates
artifacts only. Each runner builds its own runtime and tests first use and offline
restart. Configure the GitHub Actions secret `OPTOMECH_UPDATE_KEY` once with the
standard base64 encoding of a randomly generated 32-byte Ed25519 seed. Retain a
secure backup. Production launchers embed its public key. Replacing the key requires
redistributing the launcher. Only the explicit publish workflow on main uses
the secret. Local builds without `--release` use the preview key.

Public distribution still requires arranging platform signing and macOS notarization.
Sign and notarize the runtime before computing its digest. Sign launchers after
embedding the URL and digest. The current macOS build is ad hoc signed for testing.

For publication, the explicit `publish` option on main uploads the runtime assets
first, replaces the launcher assets on the `viewer` release and uploads the signed
`update-<os>-<architecture>.json` manifests last. Preserve previous
digest-named runtimes so older launchers can still be installed. The download page
is deployed separately by the Documentation workflow when GitHub Pages is configured
for Actions and the `DEPLOY_PAGES` repository variable is true. Its intended URL is
`https://e-yzc.github.io/OptoMech/download/`.
