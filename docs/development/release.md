# Releasing OptoMech

You can publish the tutorials as soon as the examples work from a checkout. Publish the Python package before registering the MCP server. The registry checks the package description on PyPI and clients need to be able to install the version named in the manifest.

## Before the first release

Follow the [Pages instructions](../site/README.md). Once you can open the site and download a scene, set the repository homepage to the site URL. Check that search crawlers can reach the HTML and sitemap.

Use the following GitHub About description.

> Open-source, AI-native optical system design, simulation and optimization. Combines non-sequential 3D ray tracing, Gaussian beam propagation, polarization tracking and optomechanical CAD. Python API, C++ engine and MCP server.

Relevant topics include `optomechanics`, `optical-design`, `ray-tracing`, `gaussian-beam`, `photonics`, `thorlabs` and `mcp-server`.

Confirm that you can publish under the name `optomech` on PyPI. Set up [Trusted Publishing](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) for `e-yzc/OptoMech`, workflow `release.yml` and environment `pypi`. Protect release tags, restrict the environment to those tags and require a reviewer.

## Preparing a version

For sequential exchange, include the [verification status](../validation/exchange-verification.md) in release notes. OpticStudio and CODE V imports are untested until an operator records the destination version, catalog, settings and ray comparisons. The new singlet field keys require updated readers.

1. Update `pyproject.toml`, the lockfile, both version fields in [server.json](../../server.json) and the tag in the [PyPI example link](../pypi.md). Keep the `mcp-name` comment in the description. The [registry](https://modelcontextprotocol.io/registry/package-types) uses it to match the package to the server.
   Before tagging, set the `uvx` pins (including the CAD extra) in the [tutorials and agent guide](../site/), [skill](../../skills/optomech/SKILL.md) and [command reference](../reference/commands.md#mcp) to the target version.
2. Rerun the [reference comparisons](../validation/validation.md). Check the tutorials, agent instructions and [model limits](../validation/known-limits.md) against any changes in the results.
3. Run `uv build` in a clean checkout. Inspect the wheel and source archive. They should contain the catalog, scene guide and viewer assets. Check for stray vendor CAD files, proprietary prescriptions and local files.
4. Tag the reviewed commit as `vX.Y.Z`. Once the [release workflow](../../.github/workflows/release.yml) is on the default branch, run it against that tag. For 0.1.0 the command is `gh workflow run release.yml --ref v0.1.0`.
5. Before approving the PyPI job, check the selected commit and the artifacts tested by [CI](../../.github/workflows/ci.yml). If you find a problem after publication, issue a new version.

## Checking the install and registering the server

Work outside the checkout so a local copy can't mask a missing file. Download the beam expander from the published PyPI description. For version 0.1.0, run

```sh
uvx optomech@0.1.0 trace beam_expander.yaml
```

Configure an MCP client to launch `uvx optomech@0.1.0 mcp` over stdio. List the tools, read the scene guide and trace the same YAML. Compare both cameras' detector readings with the CLI output. Check that the base install reports simplified collision geometry and repeat the check with the CAD extra installed.

Find the exact `mcp-name` marker in the published package description. From the checkout containing the reviewed manifest, authenticate the [registry publisher](https://modelcontextprotocol.io/registry/quickstart) as the GitHub namespace owner and run `mcp-publisher publish`. Retrieve the listing and repeat the client test using its launch settings.

Once the package is available on PyPI, verify that the live guide and downloaded skill use the same version as the tag. Try the clipping example from the skill in an empty directory with both the CLI and MCP. Link the tagged skill directory from the installation instructions.
