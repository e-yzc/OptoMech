# Native launcher

The download page at `/OptoMech/download/` selects macOS arm64 or Intel, Windows x64,
or Linux x86-64. It offers manual choices when the browser cannot identify the CPU.
Both Macs use ZIP archives containing an app. Windows gets an executable and Linux
gets a tarball preserving the executable permission.

Each small launcher contains its runtime URL and SHA-256 digest. On first use it
downloads the packaged native viewer, verifies it before extraction or execution
and atomically installs it in `~/.optomech/runtimes/<digest>`. That directory is
long-lived. Removing it requires a fresh download. Designs remain in `~/OptoMech`.

## First trace

The native viewer ships with CPU kernels compiled from the Michelson fringe
scene and every example in the gallery. On first use it copies them to
`~/.optomech/jit/<build-id>`. Numba
checks compatibility with the local CPU and compiles missing specializations
on demand. Launching from a different directory reuses the same cache.

When the native workspace starts, a background thread traces the bundled
Michelson example and loads the CAD library. Home can open during warmup.
Warmup never traces a file from your library.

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

When **Update ready** appears, save edits, choose **Quit OptoMech** and reopen
the same launcher. Closing a browser tab alone leaves the server running. No
update interrupts the active workspace. Quitting during a download cancels it.
Offline launches use the latest staged copy. If a new build fails to start
within the first 30 seconds, a normal double-click launch tries earlier copies.
Each version occupies additional disk space. The launcher retains older builds
for recovery. Vendor STEP models that were never cached remain unavailable offline.
The bundled CAD engine can still generate catalog models.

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
