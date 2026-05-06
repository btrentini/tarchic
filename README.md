# Tarchic

Tarchic is a small, original plotting library for camera-ready scientific figures. It takes the useful parts of Plotly-style declarative calls, SciencePlots-style Matplotlib defaults, and Lets-Plot-style grammar thinking, while keeping the implementation focused on reproducible paper figures.

The first target venues are ICLR, NeurIPS, and ICML for 2025 and 2026. Official template/style packages are vendored under `sty/` so the plotting presets can be checked against the paper formats they target. The default `tarchic_default` theme is derived from those venue files: 10 pt paper typography, small legends, fixed-height figures, muted teal/rose colors, and restrained dashed gray gridlines.

## Evidence Base

Tarchic defaults are based on peer-reviewed visualization guidance and university publication advice. The bibliography is kept in [`references.bib`](references.bib); README citations use the same BibTeX keys.

- Perceptual ranking favors position, common scales, and length before weaker encodings such as area, angle, or decorative volume [@cleveland1984graphical].
- Publication figures should be designed for the final support medium, with readable labels, purposeful color, conservative defaults, and no misleading decoration [@rougier2014ten; @kelleher2011ten].
- For small-sample continuous data, summary-only bar and line charts can hide outliers, spread, and multimodality, so Tarchic distribution charts overlay raw observations by default [@weissgerber2015beyond].
- The default palette avoids rainbow maps and uses explicit categorical and continuous scales informed by color-map and print-use literature [@crameri2020misuse; @borland2007rainbow; @harrower2003colorbrewer].
- The default grid, scale, label, and standard-form choices follow statistical-graphics guidance from the University of Melbourne Statistical Consulting Centre and Gordon and Finch's peer-reviewed discussion of graphical excellence [@melbourne_scc_dataviz; @gordon2015statistician].
- `direct_label=True` follows Princeton publication advice to use readable labels and direct line labels when they reduce legend lookup [@kastellec2025practical].

## Quick Start

Tarchic dependencies are managed with `uv`:

```bash
uv sync --dev
uv run pytest
```

Install the notebook execution environment and register a Jupyter kernel named `tarchic`:

```bash
uv run ./setup.sh
```

The installer uses the repo `.venv`, registers the `tarchic` kernel for editors or headless notebook execution, and does not start Jupyter or open a browser. To execute a notebook in place without a browser:

```bash
uv run ./setup.sh demo/general.ipynb
```

```python
import tarchic as tx

data = {
    "step": [1, 2, 3, 4, 1, 2, 3, 4],
    "score": [0.41, 0.48, 0.55, 0.58, 0.39, 0.44, 0.52, 0.57],
    "model": ["A", "A", "A", "A", "B", "B", "B", "B"],
}

bundle = tx.figure(
    data,
    x="step",
    y="score",
    hue="model",
    kind="line",
    venue="neurips26",
    ylabel="Accuracy",
)

bundle.save("figures/accuracy.pdf")
```

Final figures are saved with `bbox_inches="tight"` at 600 dpi. Titles are off by default because NeurIPS, ICLR, and ICML expect the caption to carry that role.

## Themes

Themes live in `themes/` as JSON. Users can create a theme from two or three seed colors:

```bash
tarchic theme --name lab-teal-rose --colors "#00846e" "#b45877" "#00a2b8" --out themes/lab-teal-rose.json
```

Bundled themes include `tarchic_default`, `tarchic_orange_blue`, `bruno_pink_cyan_teal`, `cameleone-v1`, `NVIDIA Green`, and `University of Oxford`.

Open `web/index.html` in a browser for a static palette builder. It previews analogous, complementary, split-complementary, triadic, categorical, and continuous scales, then exports a JSON theme file compatible with Tarchic.

## Chart Families

The main API is still one call:

```python
tx.figure(data, x="condition", y="score", kind="bar")
```

Axis arguments can be column names from a pandas-like DataFrame, keys from a dict or record list, integer column positions from a 2D NumPy array, structured-array field names, or direct 1D vectors:

```python
tx.figure(df, x="step", y="score", hue="model")
tx.figure(np_array, x=0, y=1, hue=2, kind="scatter")
tx.figure(x=np.arange(4), y=np.array([0.2, 0.4, 0.5, 0.7]))
```

Inputs are resolved before plotting. Missing columns report available fields, mismatched x/y/hue lengths fail early, strings without `data=` are rejected as ambiguous column names, and one-column 2D vectors are flattened with a warning.

Supported `kind` values now include:

- `line`, `step`, `area`, `scatter`, `scatter3d`
- `sankey` for source-target-value flow diagrams
- `bar`, `barh`, `lollipop`, `errorbar`
- `table_bar` for a compact table paired with horizontal bars
- `hist`, `box`, `violin` for distribution views
- `heatmap`, `corr` for matrix and correlation views
- `vector_field`, `stream` for quiver, streamline, divergence, curl, and flow diagnostics
- `stacked_bar`, `waterfall` for executive analytical panels with explicit baselines
- `pareto`, `dual_axis` for bar-plus-secondary-axis panels

Line and step charts support confidence intervals with either a symmetric half-width column or explicit lower/upper bound columns:

```python
tx.figure(data, x="step", y="score", hue="model", kind="line", ci="sem")
tx.figure(data, x="step", y="score", kind="line", ci_low="lo", ci_high="hi")
```

Confidence bands are included in the bottom legend by default; use `ci_label="95% CI"` to customize the suffix or `ci_label=False` to suppress the band entry.

Categorical color encodings are included in the legend by default, including grouped lines/scatters/bars, distribution groups, signed waterfall colors, and per-bar style overrides. Heatmaps and correlation matrices include compact color-scale legends.

Use `kind="vector_field"` or `kind="stream"` with `u` and `v` component columns for scientific flow diagnostics. `vector_metric` can be `magnitude`, `energy`, `direction`, `divergence`, `curl`, `compression`, `z`, or `none`:

```python
tx.figure(field, x="x", y="y", u="u", v="v", kind="vector_field", vector_metric="divergence")
tx.figure(field, x="x", y="y", u="u", v="v", kind="stream", vector_metric="curl")
tx.vector_field_grid(field_bank, tile="field", x="x", y="y", u="u", v="v", columns=4)
```

Use `kind="scatter3d"` with `z="..."` and optional `zlabel="..."` for manifold or point-cloud geometry. The 3D view uses equalized x/y/z limits so torus, cylinder, ring, and Swiss-roll structures are not visually stretched. Dense point clouds can be made readable with `point_size`, `point_alpha`, and `max_points`:

```python
tx.figure(points, x="x", y="y", z="z", hue="region", kind="scatter3d", point_size=6, point_alpha=0.55, max_points=700)
```

High-dimensional matrices can be projected with dependency-free PCA. Pass feature columns through `x=[...]` or `features=[...]`, or pass a raw 2D matrix directly through `x`. `pca_components` controls how many components are computed; 2D scatter displays PC1-PC2 and 3D scatter displays PC1-PC3:

```python
tx.figure(assay, x=["gene_0", "gene_1", "gene_2", "gene_3"], hue="cell_state", kind="scatter3d", pca_components=3)
tx.figure(x=feature_matrix, kind="scatter", pca_components=2)
```

Use `kind="sankey"` with declarative `layers` and `connects_to` when the figure is a pipeline. Each connection can be a number, `(value, hue)`, or a mapping with `value`/`count`/`weight` and `hue`/`class`/`group`:

```python
tx.figure(
    kind="sankey",
    layers=[["Raw"], ["QC", "Discarded"], ["Model", "Review"], ["Validated"]],
    connects_to={
        "Raw": {
            "QC": {"value": 80, "hue": "Retained"},
            "Discarded": {"value": 20, "hue": "Excluded"},
        },
        "QC": {"Model": (62, "Retained"), "Review": (18, "Review")},
        "Model": {"Validated": {"count": 48, "class": "Retained"}},
        "Review": {"Validated": {"weight": 14, "group": "Review"}},
    },
    annotation_bar=True,
)
```

The table form still works when your data already exists as edges: `tx.figure(flows, x="source", y="target", z="count", hue="class", kind="sankey")`.

Bar charts support print-oriented decoration:

```python
tx.figure(
    data,
    x="condition",
    y="score",
    kind="bar",
    bar_decoration=["shadow", "stripe", "outline", "line"],
    annotation_bar=True,
    reference=0.70,
    reference_label="Recovery target",
    reference_style={"color": "#1e1e1e", "linewidth": 1.0},
)
```

Use `annotation_bar=True` to add value annotations at the bar edge. It works for plain, grouped, horizontal, stacked, Pareto, dual-axis, and waterfall bar charts; `value_labels=True` remains available for older notebooks and for matrix-cell labels. Use `bar_decoration="dot"` for dotted fills, `bar_decoration="stripe"` for striped fills, and `table_columns=[...]` with `kind="table_bar"` for table-plus-bar panels. Reference lines are included in the legend by default; use `reference_label="..."` for the legend text, `reference_style={...}` for Matplotlib line styling, or `reference_label=False` to hide the reference entry.

Use `bar_style` when individual bars need their own styling. For grouped bars, keys can target a full hue group, one exact `(category, hue)` bar, or a category-major matrix where each row is one x-axis category and each item in that row is one hue bar:

```python
tx.figure(
    data,
    x="condition",
    y="score",
    hue="model",
    kind="bar",
    bar_style={
        "Baseline": {"alpha": 0.45},
        ("Pulse", "Tarchic"): {
            "color": "#f97316",
            "hatch": "xx",
            "linewidth": 1.1,
            "legend_label": "Pulse rescue",
        },
    },
)

tx.figure(
    data,
    x="condition",
    y="score",
    hue="model",
    kind="bar",
    bar_style=[
        [{"decoration": "dot"}, {"decoration": "stripe"}],
        [{"decoration": "clean"}, {"color": "#0ea5e9"}],
    ],
)
```

Per-bar color, hatch, and decoration overrides are added to the bottom legend automatically. Use `legend_label="..."` for a paper-ready label, `legend=True` to force an inferred label, or `show_legend=False` to suppress one override.

For dense paper-style evidence panels inspired by molecular modelling figures, use hatching on grouped bars, pair diagnostics, and process grids:

```python
tx.figure(benchmark, x="set", y="top1", hue="metric", kind="bar", hatch=True)
tx.figure(failures, x="cause", y="count", kind="pareto", reference=80)
tx.figure(panel, x="stage", y="failures", y2="coverage", kind="dual_axis")
tx.pair_diagnostics(diagnostics, columns=["rmsd", "energy", "torsions"], hue="split")
tx.trajectory_grid(samples, row="ligand", step="stage", x="x", y="y", hue="fragment", context=pocket)
```

Use `highlight_label="Tarchic"` when a grouped chart should keep one label at full opacity and mute the rest:

```python
tx.figure(
    data,
    x="step",
    y="score",
    hue="method",
    kind="line",
    highlight_label="Tarchic",
)
```

Use `direct_label=True` for grouped line-like charts when direct endpoint labels are useful in addition to the bottom legend:

```python
tx.figure(
    data,
    x="step",
    y="score",
    hue="method",
    kind="line",
    highlight_label="Tarchic",
    direct_label=True,
)
```

## Scientific Guardrails

Tarchic defaults are intentionally conservative:

- Bar, horizontal-bar, lollipop, area, table-bar, stacked-bar, and waterfall charts include zero in the plotted baseline unless explicitly overridden where supported.
- Numeric chart kinds reject non-finite values instead of silently plotting `NaN` or infinity.
- `errorbar` requires `error_y`; `heatmap` requires `z`; `vector_field` and `stream` require `u`/`v`; `stacked_bar` requires `hue`.
- Heatmap and correlation cell labels choose white, gray, or black text from the rendered cell color, not from the raw numeric value.
- Box and violin plots overlay raw observations by default; pass `show_points=False` only when point-level disclosure is inappropriate or too dense.
- Stacked bars keep positive and negative values on separate baselines.
- Correlation matrices use complete finite numeric rows and a fixed `[-1, 1]` color scale.
- Legends, axes, labels, tables, and colorbars are treated as separate layout elements so they do not silently collide.

## Design Defaults

- 10 pt paper-body assumptions, with 11 pt axis labels, 9 pt tick text, and 7.2 pt legend text.
- Every figure uses the same default height, independent of column/full/numeric width, so panels align cleanly in a paper or notebook.
- Medium-light gray dashed gridlines behind the data.
- Bottom legends, horizontal, outside the plotting area.
- Axis labels, tick labels, plot region, titles, and legends are treated as separate layout bands; Tarchic measures them after drawing and adjusts spacing to avoid overlaps.
- X- and y-axis tick labels are measured after rendering; crowded labels stay horizontal when a layout expansion solves the overlap, otherwise they rotate to 90 degrees when there is enough row/column space.
- Small data margins and 1 pt outward offset on left/bottom spines.
- Vector-first export for line, scatter, and bar plots.
- Color-blind-aware contrast checks for text and swatches.

## Legal, Licenses, and Third-Party Notices

Tarchic source code is released under the MIT License. The root [`LICENSE`](LICENSE) file is the controlling license for Tarchic-authored code, examples, docs, themes, and the static web UI unless a file says otherwise. SPDX identifier: `MIT`.

This section is a practical compliance summary, not legal advice. Copyright, trademark, contract, privacy, and consumer-protection rules vary by jurisdiction, including between the United States, the United Kingdom, the EU, and other countries. For commercial release, redistribution, or institutional use, have counsel review the exact release artifact.

### Third-Party References

Tarchic is inspired by, but does not vendor plotting source code from, these MIT-licensed projects:

| Project | Role in Tarchic | License notice |
| --- | --- | --- |
| [Plotly.py](https://github.com/plotly/plotly.py) | Declarative plotting and export inspiration | [`third_party/licenses/plotly.py-LICENSE.txt`](third_party/licenses/plotly.py-LICENSE.txt) |
| [SciencePlots](https://github.com/garrettj403/SciencePlots) | Scientific Matplotlib style inspiration | [`third_party/licenses/SciencePlots-LICENSE`](third_party/licenses/SciencePlots-LICENSE) |
| [Lets-Plot](https://github.com/JetBrains/lets-plot) | Grammar-of-graphics design inspiration | [`third_party/licenses/lets-plot-LICENSE`](third_party/licenses/lets-plot-LICENSE) |

The MIT License requires that copyright and permission notices be included in copies or substantial portions of the software. Keep `third_party/licenses/` with any source distribution that includes material copied or adapted from those projects. At present, Tarchic uses these projects as references only.

Scholarly visualization references are separate from software license obligations and are listed in [`references.bib`](references.bib). Cite those works in papers, docs, or reports when Tarchic's defaults materially shape a figure.

### Conference Templates

The `sty/` directory contains official public template/style packages downloaded for reference and validation:

- ICLR 2025/2026 templates from the ICLR Master-Template repository.
- NeurIPS 2025/2026 templates from NeurIPS media links.
- ICML 2025/2026 templates from ICML media links.

These files remain owned by their original authors or conference/template maintainers. Tarchic does not claim ownership of them, does not modify them, and is not affiliated with or endorsed by ICLR, NeurIPS, ICML, Plotly, JetBrains, SciencePlots, or their maintainers. Some bundled LaTeX files, such as `fancyhdr.sty`, `natbib.sty`, `algorithm.sty`, and `algorithmic.sty`, carry their own notices and licenses in the files themselves.

For conservative redistribution practice, `sty/` is treated as repository reference material and is excluded from default Python source distributions unless the release maintainer explicitly rechecks the template redistribution terms for the target release.

### Compliance Checklist

- Preserve `LICENSE`, this README section, and `third_party/licenses/` in source distributions.
- Do not remove copyright, license, or attribution notices from third-party files.
- Do not imply official endorsement by conferences, upstream projects, or trademark owners.
- Treat venue presets as best-effort helpers, not guarantees of conference acceptance or format-checker compliance.
- Use synthetic or properly licensed data in examples; the bundled demo notebook uses synthetic data only.
- Before publishing a package, generate or review a dependency inventory/SBOM and run vulnerability/license scanning appropriate for the release context.
- If future code copies or adapts upstream implementation details, add file-level attribution and update the third-party notices before release.
