# Previewing the OptoMech wiki

Run these commands at the repository root, then open [the local site](http://127.0.0.1:8080/).

```sh
uv run --locked scripts/docs/build_docs.py
uv run python -m http.server 8080 --directory build/site --bind 127.0.0.1
```

Edit the text here and the scenes in `examples/`. The files under `build/site/` are generated. Run the first command again after each edit and refresh the page.

Link articles by their Markdown filenames, including any section anchors. The builder converts these links to HTML. Register new pages in `SECTIONS`, `LABELS` and `DESCRIPTIONS` in `scripts/docs/build_docs.py`.

Store wiki screenshots in `figures/` as PNG files. Link the full-size image and use the same path for the preview. The builder copies referenced images into the published site. Use `capture-panel` for a narrow panel or `capture-dialog` for a dialog. Check the selected component, units and sampling against the surrounding instructions when updating a capture.

For bench experiments the drawing after the first paragraph comes from `figures/<scene>.svg`. It's a hand-drawn schematic. If you move an optic or change a part, check the drawing and its labels too. The link below the drawing opens the top and side views generated from the actual trace. The builder runs that trace on a temporary copy of the YAML file offered for download.

The builder uses its own lockfile for Markdown. It also converts `docs/validation/validation.md`, points its source links at GitHub and checks local links and anchors. It checks detector readings for benches and traces the downloadable Cooke triplet with the sequential command. If you change a scene, rerun the tutorial by hand to check any numbers in the text, including the results of optimization.

## Publishing on GitHub Pages

Pull requests run the Documentation workflow. To publish from `main`, choose **GitHub Actions** as the Pages source and set the Actions variable `DEPLOY_PAGES` to `true`. Run the workflow on `main` or push to that branch.

Open the [homepage](https://e-yzc.github.io/OptoMech/), download a scene and check the URLs in the [sitemap](https://e-yzc.github.io/OptoMech/sitemap.xml). If you move the site, change `BASE` in the builder before deploying so the canonical URLs and sitemap point to the new location.
