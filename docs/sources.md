# Sources and License Notes

Tarchic uses upstream projects as design references, not as vendored plotting source.

## Plotting Libraries

- Plotly.py: MIT license. Reference ideas: declarative figure construction, browser-friendly export mindset, explicit static-image export.
- SciencePlots: MIT license. Reference ideas: Matplotlib style bundles for scientific figures, journal/conference sizing, LaTeX-aware output.
- Lets-Plot: MIT license. Reference ideas: grammar-of-graphics structure, layered aesthetics, and multiplatform rendering discipline.

License texts are stored in `third_party/licenses/`.
No upstream plotting implementation is vendored in `src/tarchic`.

## Conference Templates

- ICLR 2025: `sty/iclr25`, from `https://github.com/ICLR/Master-Template/raw/master/iclr2025.zip`.
- ICLR 2026: `sty/iclr26`, from `https://github.com/ICLR/Master-Template/raw/master/iclr2026.zip`.
- NeurIPS 2025: `sty/neurips25`, from `https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip`.
- NeurIPS 2026: `sty/neurips26`, from `https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip`.
- ICML 2025: `sty/icml25`, from `https://media.icml.cc/Conferences/ICML2025/Styles/icml2025.zip`.
- ICML 2026: `sty/icml26`, from `https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip`.

These template files are repository reference material. They are intentionally excluded from default Python package distributions by `MANIFEST.in` unless a release maintainer rechecks redistribution terms for the release target.

## Extracted Figure Requirements

- NeurIPS and ICLR use a single-column text block of 5.5 inches by 9 inches, 10 pt body text, and 11 pt leading.
- ICML uses two columns with 6.75 inches total width, 0.25 inches between columns, and 3.25 inch column figures by default.
- ICML explicitly asks that figure captions carry the title function, not titles inside graphics.
- Figures should be legible in grayscale, avoid weak lines, and prefer vector graphics for experimental plots.
- Tables should avoid vertical rules; Tarchic focuses on plots, but the same minimal-ink principle informs grid and spine defaults.
