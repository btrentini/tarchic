import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.transforms import Bbox

from tarchic import figure, figure_size, pair_diagnostics, trajectory_grid, vector_field_grid


def test_figure_bundle_saves_pdf(tmp_path):
    bundle = figure(
        {"x": [1, 2, 3, 1, 2, 3], "y": [0.2, 0.4, 0.5, 0.3, 0.38, 0.48], "g": ["A", "A", "A", "B", "B", "B"]},
        x="x",
        y="y",
        hue="g",
        venue="icml26",
    )
    output = bundle.save(tmp_path / "plot.pdf")
    assert output.exists()
    assert output.stat().st_size > 0
    plt.close(bundle.fig)


def test_legend_has_separate_layout_band():
    bundle = figure(
        {
            "x": [1, 2, 3, 1, 2, 3, 1, 2, 3],
            "y": [0.2, 0.4, 0.5, 0.3, 0.38, 0.48, 0.24, 0.41, 0.53],
            "g": ["Long baseline label", "Long baseline label", "Long baseline label", "Tarchic method", "Tarchic method", "Tarchic method", "Ablation variant", "Ablation variant", "Ablation variant"],
        },
        x="x",
        y="y",
        hue="g",
        venue="icml26",
        xlabel="Very long x axis label",
        ylabel="Very long y axis label",
    )
    bundle.fig.canvas.draw()
    renderer = bundle.fig.canvas.get_renderer()
    legend = bundle.ax.get_legend()
    assert legend is not None
    legend_bbox = legend.get_window_extent(renderer)
    axes_bbox = bundle.ax.get_window_extent(renderer)
    x_axis_bbox = bundle.ax.xaxis.get_tightbbox(renderer)
    y_axis_bbox = bundle.ax.yaxis.get_tightbbox(renderer)
    assert x_axis_bbox is not None
    assert y_axis_bbox is not None
    legend_gap = renderer.points_to_pixels(1.25)
    assert not _overlaps(legend_bbox, x_axis_bbox, pad=legend_gap)
    assert not _overlaps(legend_bbox, y_axis_bbox, pad=4.0)
    assert x_axis_bbox.y0 - legend_bbox.y1 == pytest.approx(legend_gap)
    assert legend_bbox.x0 == pytest.approx(axes_bbox.x0)
    assert legend_bbox.x1 == pytest.approx(axes_bbox.x1)
    plt.close(bundle.fig)


def test_legend_wraps_into_grid_inside_plot_width():
    labels = ["Point cloud", "Time series", "Dose prior", "3D shape", "Batch QC", "Transfer"]
    bundle = figure(
        {
            "x": [point for _label in labels for point in [0, 1]],
            "y": [value for index, _label in enumerate(labels) for value in [0.2 + index * 0.04, 0.28 + index * 0.04]],
            "g": [label for label in labels for _point in [0, 1]],
        },
        x="x",
        y="y",
        hue="g",
        venue="icml26",
        xlabel="Assay time",
        ylabel="Response",
    )
    bundle.fig.canvas.draw()
    renderer = bundle.fig.canvas.get_renderer()
    legend = bundle.ax.get_legend()
    assert legend is not None
    legend_bbox = legend.get_window_extent(renderer)
    axes_bbox = bundle.ax.get_window_extent(renderer)
    x_axis_bbox = bundle.ax.xaxis.get_tightbbox(renderer)
    text_bboxes = [text.get_window_extent(renderer) for text in legend.get_texts()]

    assert getattr(legend, "_ncols") == 2
    assert x_axis_bbox is not None
    assert legend_bbox.x0 == pytest.approx(axes_bbox.x0)
    assert legend_bbox.x1 == pytest.approx(axes_bbox.x1)
    assert x_axis_bbox.y0 - legend_bbox.y1 == pytest.approx(renderer.points_to_pixels(1.25))
    for index, left in enumerate(text_bboxes):
        assert legend_bbox.x0 <= left.x0
        assert left.x1 <= legend_bbox.x1
        for right in text_bboxes[index + 1 :]:
            assert not _overlaps(left, right, pad=1.0)
    plt.close(bundle.fig)


def test_figure_height_is_constant_across_width_and_aspect_requests():
    sizes = [
        figure_size("icml26", width="column", aspect=0.68),
        figure_size("icml26", width="full", aspect=0.42),
        figure_size("neurips26", width=4.2, aspect=0.82),
    ]
    heights = {round(height, 6) for _width, height in sizes}
    assert heights == {3.0}

    compact = figure({"x": ["A", "B"], "y": [0.2, 0.4]}, x="x", y="y", kind="bar", width="column", aspect=0.42)
    wide = figure({"x": ["A", "B"], "y": [0.2, 0.4]}, x="x", y="y", kind="bar", width="full", aspect=0.82)
    assert compact.fig.get_size_inches()[1] == pytest.approx(wide.fig.get_size_inches()[1])
    plt.close(compact.fig)
    plt.close(wide.fig)


def test_x_tick_labels_expand_horizontally_when_width_can_solve_overlap():
    labels = ["Spatial boundary", "Temporal drift", "Dose transfer", "Cross-site", "Held-out"]
    bundle = figure(
        {"task": labels, "score": [0.52, 0.61, 0.68, 0.64, 0.59]},
        x="task",
        y="score",
        kind="bar",
        venue="icml26",
    )
    bundle.fig.canvas.draw()
    renderer = bundle.fig.canvas.get_renderer()
    boxes = [label.get_window_extent(renderer) for label in bundle.ax.get_xticklabels()]
    assert getattr(bundle.ax, "_tarchic_x_tick_layout") == "expanded"
    assert bundle.fig.get_size_inches()[0] > 3.25
    assert all(label.get_rotation() == 0 for label in bundle.ax.get_xticklabels())
    for left, right in zip(boxes, boxes[1:]):
        assert not _overlaps(left, right, pad=1.0)
    plt.close(bundle.fig)


def test_x_tick_labels_rotate_when_horizontal_expansion_cannot_fit():
    labels = [f"Very long benchmark split label {index} with extra detail" for index in range(8)]
    bundle = figure(
        {"task": labels, "score": list(range(1, 9))},
        x="task",
        y="score",
        kind="bar",
        venue="neurips26",
        width="full",
    )
    assert getattr(bundle.ax, "_tarchic_x_tick_layout") == "rotated"
    assert all(label.get_rotation() == 90 for label in bundle.ax.get_xticklabels())
    bundle.fig.canvas.draw()
    renderer = bundle.fig.canvas.get_renderer()
    axes_bbox = bundle.ax.get_window_extent(renderer)
    label_boxes = [label.get_window_extent(renderer) for label in bundle.ax.get_xticklabels()]
    gap = renderer.points_to_pixels(1.0)
    assert max(box.y1 for box in label_boxes) <= axes_bbox.y0 - gap
    assert min(box.y0 for box in label_boxes) >= 0.0
    plt.close(bundle.fig)


def test_y_tick_labels_rotate_when_left_band_would_be_too_wide():
    labels = ["Longish label one", "Longish label two"]
    bundle = figure(
        {"category": labels, "score": [0.42, 0.71]},
        x="category",
        y="score",
        kind="barh",
        venue="icml26",
    )
    assert getattr(bundle.ax, "_tarchic_y_tick_layout") == "rotated"
    assert all(label.get_rotation() == 90 for label in bundle.ax.get_yticklabels())

    bundle.fig.canvas.draw()
    renderer = bundle.fig.canvas.get_renderer()
    axes_bbox = bundle.ax.get_window_extent(renderer)
    label_boxes = [label.get_window_extent(renderer) for label in bundle.ax.get_yticklabels()]
    gap = renderer.points_to_pixels(1.0)
    assert max(box.x1 for box in label_boxes) <= axes_bbox.x0 - gap
    for lower, upper in zip(sorted(label_boxes, key=lambda box: box.y0), sorted(label_boxes, key=lambda box: box.y0)[1:]):
        assert not _overlaps(lower, upper, pad=renderer.points_to_pixels(2.0))
    plt.close(bundle.fig)


def test_y_tick_labels_expand_left_when_rotation_would_overlap_rows():
    labels = [f"Very long response phenotype label {index} with pathway detail" for index in range(6)]
    bundle = figure(
        {"category": labels, "score": list(range(1, 7))},
        x="category",
        y="score",
        kind="barh",
        venue="icml26",
    )
    assert getattr(bundle.ax, "_tarchic_y_tick_layout") == "expanded"
    assert all(label.get_rotation() == 0 for label in bundle.ax.get_yticklabels())
    assert bundle.fig.subplotpars.left == pytest.approx(0.42)
    plt.close(bundle.fig)


def test_pair_diagnostics_legend_has_own_grid_band_below_x_axis():
    data = {
        "rmsd": [0.18, 0.24, 0.31, 0.42, 0.53, 0.61, 0.72, 0.84],
        "energy_delta": [-2.4, -2.1, -1.7, -1.2, -0.6, -0.3, 0.1, 0.4],
        "torsions": [2, 3, 4, 5, 6, 7, 8, 9],
        "molecular_weight": [210, 250, 280, 330, 360, 410, 480, 520],
        "split": ["Small ligands", "Small ligands", "Small ligands", "Small ligands", "Large ligands", "Large ligands", "Large ligands", "Large ligands"],
    }
    bundle = pair_diagnostics(
        data,
        columns=["rmsd", "energy_delta", "torsions", "molecular_weight"],
        hue="split",
        venue="icml26",
        width="full",
        aspect=0.82,
    )
    bundle.fig.canvas.draw()
    renderer = bundle.fig.canvas.get_renderer()
    legend = bundle.fig.legends[0]
    legend_bbox = legend.get_window_extent(renderer)
    x_axis_boxes = [axis.xaxis.get_tightbbox(renderer) for axis in bundle.ax[-1, :]]
    x_axis_boxes = [box for box in x_axis_boxes if box is not None]
    axes_bbox = _bbox_union([axis.get_window_extent(renderer) for axis in bundle.ax.flat])
    gap = renderer.points_to_pixels(1.25)

    assert legend_bbox.x0 == pytest.approx(axes_bbox.x0)
    assert legend_bbox.x1 == pytest.approx(axes_bbox.x1)
    assert min(box.y0 for box in x_axis_boxes) - legend_bbox.y1 >= gap - 0.75
    for box in x_axis_boxes:
        assert not _overlaps(legend_bbox, box, pad=gap - 0.75)
    plt.close(bundle.fig)


def test_decorated_bar_options_render():
    bundle = figure(
        {"x": ["A", "B", "C"], "y": [0.4, 0.55, 0.62]},
        x="x",
        y="y",
        kind="bar",
        bar_decoration=["shadow", "stripe", "outline", "line"],
        value_labels=True,
        reference=0.5,
    )
    assert len(bundle.ax.patches) >= 3
    assert len(bundle.ax.lines) >= 1
    assert any(patch.get_hatch() for patch in bundle.ax.patches)
    plt.close(bundle.fig)


def test_annotation_bar_labels_plain_grouped_and_horizontal_bars():
    plain = figure(
        {"x": ["A", "B", "C"], "y": [0.4, 0.55, 0.62]},
        x="x",
        y="y",
        kind="bar",
        annotation_bar=True,
    )
    assert [text.get_text() for text in plain.ax.texts] == ["0.40", "0.55", "0.62"]
    plt.close(plain.fig)

    grouped = figure(
        {
            "x": ["A", "B", "A", "B"],
            "y": [0.4, 0.55, 0.62, 0.70],
            "g": ["Baseline", "Baseline", "Tarchic", "Tarchic"],
        },
        x="x",
        y="y",
        hue="g",
        kind="bar",
        annotation_bar=True,
    )
    assert len(grouped.ax.texts) == 4
    assert "0.70" in [text.get_text() for text in grouped.ax.texts]
    plt.close(grouped.fig)

    horizontal = figure(
        {"x": ["A", "B"], "y": [0.4, 0.55]},
        x="x",
        y="y",
        kind="barh",
        annotation_bar=True,
    )
    assert [text.get_text() for text in horizontal.ax.texts] == ["0.40", "0.55"]
    plt.close(horizontal.fig)


def test_annotation_bar_labels_stacked_totals_at_stack_edge():
    bundle = figure(
        {
            "x": ["A", "A", "B", "B"],
            "part": ["p", "q", "p", "q"],
            "value": [0.1, 0.2, 0.3, -0.1],
        },
        x="x",
        y="value",
        hue="part",
        kind="stacked_bar",
        annotation_bar=True,
    )
    labels = [text.get_text() for text in bundle.ax.texts]
    assert "0.30" in labels
    assert "-0.10" in labels
    assert len(bundle.ax.texts) == 3
    plt.close(bundle.fig)


def test_annotation_bar_labels_pareto_dual_axis_and_waterfall_bars():
    pareto = figure(
        {"cause": ["Minor", "Major", "Moderate"], "count": [4, 12, 7]},
        x="cause",
        y="count",
        kind="pareto",
        annotation_bar=True,
    )
    primary_ax, _secondary_ax = pareto.ax
    assert [text.get_text() for text in primary_ax.texts] == ["12.00", "7.00", "4.00"]
    plt.close(pareto.fig)

    dual = figure(
        {"stage": ["Parse", "Align"], "failures": [18, 9], "coverage": [0.55, 0.72]},
        x="stage",
        y="failures",
        y2="coverage",
        kind="dual_axis",
        annotation_bar=True,
    )
    primary_ax, _secondary_ax = dual.ax
    assert [text.get_text() for text in primary_ax.texts] == ["18.00", "9.00"]
    plt.close(dual.fig)

    waterfall = figure(
        {"stage": ["A", "B", "C"], "delta": [0.3, -0.1, 0.2]},
        x="stage",
        y="delta",
        kind="waterfall",
        annotation_bar=True,
    )
    assert [text.get_text() for text in waterfall.ax.texts] == ["+0.30", "-0.10", "+0.20"]
    plt.close(waterfall.fig)


def test_bar_style_targets_exact_grouped_bar():
    bundle = figure(
        {
            "condition": ["A", "B", "A", "B"],
            "score": [0.42, 0.51, 0.58, 0.67],
            "model": ["Control", "Control", "Tarchic", "Tarchic"],
        },
        x="condition",
        y="score",
        hue="model",
        kind="bar",
        bar_style={
            "Control": {"alpha": 0.35},
            ("A", "Tarchic"): {
                "color": "#f97316",
                "hatch": "xx",
                "edgecolor": "#1e1e1e",
                "linewidth": 1.2,
            },
        },
    )
    bars = bundle.ax.patches
    assert bars[0].get_alpha() == pytest.approx(0.35)
    assert bars[1].get_alpha() == pytest.approx(0.35)
    assert bars[2].get_facecolor() == pytest.approx(to_rgba("#f97316"))
    assert bars[2].get_hatch() == "xx"
    assert bars[2].get_edgecolor() == pytest.approx(to_rgba("#1e1e1e"))
    assert bars[2].get_linewidth() == pytest.approx(1.2)
    plt.close(bundle.fig)


def test_bar_style_matrix_is_category_major_for_grouped_bars():
    bundle = figure(
        {
            "condition": ["A", "B", "A", "B"],
            "score": [0.42, 0.51, 0.58, 0.67],
            "model": ["Control", "Control", "Tarchic", "Tarchic"],
        },
        x="condition",
        y="score",
        hue="model",
        kind="bar",
        bar_style=[
            [{"decoration": "dot"}, {"hatch": "xx"}],
            [{"decoration": "stripe"}, {"color": "#0ea5e9"}],
        ],
    )
    bars = bundle.ax.patches
    assert bars[0].get_hatch() == "..."
    assert bars[1].get_hatch() == "///"
    assert bars[2].get_hatch() == "xx"
    assert bars[3].get_facecolor() == pytest.approx(to_rgba("#0ea5e9"))
    plt.close(bundle.fig)


def test_bar_style_visual_overrides_are_added_to_legend():
    bundle = figure(
        {
            "condition": ["A", "B", "A", "B"],
            "score": [0.42, 0.51, 0.58, 0.67],
            "model": ["Control", "Control", "Tarchic", "Tarchic"],
        },
        x="condition",
        y="score",
        hue="model",
        kind="bar",
        bar_style={
            ("A", "Tarchic"): {
                "color": "#f97316",
                "hatch": "xx",
                "edgecolor": "#1e1e1e",
                "linewidth": 1.2,
            },
            ("B", "Tarchic"): {"decoration": "stripe", "legend_label": "Striped Tarchic"},
        },
    )
    legend = bundle.ax.get_legend()
    assert legend is not None
    labels = list(legend._tarchic_labels)
    assert "Control" in labels
    assert "Tarchic" in labels
    assert "A - Tarchic" in labels
    assert "Striped Tarchic" in labels

    styled_handle = legend._tarchic_handles[labels.index("A - Tarchic")]
    striped_handle = legend._tarchic_handles[labels.index("Striped Tarchic")]
    assert styled_handle.get_facecolor() == pytest.approx(to_rgba("#f97316"))
    assert styled_handle.get_hatch() == "xx"
    assert styled_handle.get_edgecolor() == pytest.approx(to_rgba("#1e1e1e"))
    assert striped_handle.get_hatch() == "///"
    plt.close(bundle.fig)


def test_bar_style_can_suppress_extra_legend_entries():
    bundle = figure(
        {
            "condition": ["A", "B", "A", "B"],
            "score": [0.42, 0.51, 0.58, 0.67],
            "model": ["Control", "Control", "Tarchic", "Tarchic"],
        },
        x="condition",
        y="score",
        hue="model",
        kind="bar",
        bar_style={("A", "Tarchic"): {"color": "#f97316", "show_legend": False}},
    )
    legend = bundle.ax.get_legend()
    assert legend is not None
    assert "A - Tarchic" not in legend._tarchic_labels
    plt.close(bundle.fig)


def test_reference_line_is_customizable_and_appears_in_legend():
    bundle = figure(
        {
            "condition": ["A", "B", "A", "B"],
            "score": [0.42, 0.51, 0.58, 0.67],
            "model": ["Control", "Control", "Tarchic", "Tarchic"],
        },
        x="condition",
        y="score",
        hue="model",
        kind="bar",
        reference=0.60,
        reference_label="Target recovery",
        reference_style={"color": "#0ea5e9", "linewidth": 1.4, "linestyle": ":"},
    )
    reference_lines = [line for line in bundle.ax.lines if line.get_label() == "Target recovery"]
    assert len(reference_lines) == 1
    assert reference_lines[0].get_color() == "#0ea5e9"
    assert reference_lines[0].get_linewidth() == pytest.approx(1.4)
    assert reference_lines[0].get_ydata()[0] == pytest.approx(0.60)
    legend = bundle.ax.get_legend()
    assert legend is not None
    assert "Target recovery" in legend._tarchic_labels
    plt.close(bundle.fig)


def test_reference_line_gets_default_legend_label():
    bundle = figure(
        {"condition": ["A", "B"], "score": [0.42, 0.51]},
        x="condition",
        y="score",
        kind="bar",
        reference=0.5,
    )
    legend = bundle.ax.get_legend()
    assert legend is not None
    assert "Reference = 0.5" in legend._tarchic_labels
    plt.close(bundle.fig)


def test_reference_line_legend_can_be_suppressed():
    bundle = figure(
        {"condition": ["A", "B"], "score": [0.42, 0.51]},
        x="condition",
        y="score",
        kind="bar",
        reference=0.5,
        reference_label=False,
    )
    assert bundle.ax.get_legend() is None
    plt.close(bundle.fig)


def test_table_bar_chart_renders_table_and_bars():
    bundle = figure(
        {
            "method": ["Base", "Tarchic", "Oracle"],
            "score": [0.61, 0.74, 0.82],
            "delta": [0.0, 0.13, 0.21],
            "params": [1.0, 1.1, 2.0],
        },
        x="score",
        y="method",
        kind="table_bar",
        table_columns=["delta", "params"],
        width="full",
    )
    assert len(bundle.ax.tables) == 1
    assert len(bundle.ax.patches) >= 3
    assert bundle.ax.get_legend() is not None
    assert list(bundle.ax.get_legend()._tarchic_labels) == ["Base", "Tarchic", "Oracle"]
    plt.close(bundle.fig)


def test_additional_chart_kinds_render():
    for kind in ["area", "step", "lollipop", "errorbar", "barh"]:
        kwargs = {"error_y": [0.1, 0.08, 0.06]} if kind == "errorbar" else {}
        bundle = figure(
            {"x": ["A", "B", "C"], "y": [0.4, 0.55, 0.62], "err": [0.1, 0.08, 0.06]},
            x="x",
            y="y",
            kind=kind,
            **kwargs,
        )
        assert bundle.ax.has_data()
        plt.close(bundle.fig)


def test_line_confidence_interval_renders_symmetric_band():
    bundle = figure(
        {"step": [0, 1, 2], "score": [0.42, 0.56, 0.63], "sem": [0.04, 0.05, 0.03]},
        x="step",
        y="score",
        ci="sem",
        kind="line",
        ci_alpha=0.22,
    )
    bands = [collection for collection in bundle.ax.collections if isinstance(collection, PolyCollection)]
    assert len(bands) == 1
    assert bands[0].get_alpha() == pytest.approx(0.22)
    assert bands[0].get_label() == "score confidence interval"
    assert len(bundle.ax.lines) == 1
    legend = bundle.ax.get_legend()
    assert legend is not None
    assert list(legend._tarchic_labels) == ["score", "score confidence interval"]
    plt.close(bundle.fig)


def test_grouped_line_confidence_interval_uses_explicit_bounds():
    bundle = figure(
        {
            "step": [0, 1, 2, 0, 1, 2],
            "score": [0.42, 0.56, 0.63, 0.38, 0.49, 0.58],
            "low": [0.38, 0.51, 0.59, 0.34, 0.44, 0.53],
            "high": [0.46, 0.61, 0.67, 0.42, 0.54, 0.63],
            "model": ["Base", "Base", "Base", "Tarchic", "Tarchic", "Tarchic"],
        },
        x="step",
        y="score",
        hue="model",
        ci_low="low",
        ci_high="high",
        kind="line",
    )
    bands = [collection for collection in bundle.ax.collections if isinstance(collection, PolyCollection)]
    assert len(bands) == 2
    assert [line.get_label() for line in bundle.ax.lines] == ["Base", "Tarchic"]
    legend = bundle.ax.get_legend()
    assert legend is not None
    assert list(legend._tarchic_labels) == [
        "Base",
        "Base confidence interval",
        "Tarchic",
        "Tarchic confidence interval",
    ]
    plt.close(bundle.fig)


def test_confidence_interval_inputs_fail_clearly():
    data = {"x": [0, 1], "y": [0.4, 0.6], "ci": [0.05, 0.06], "lo": [0.35, 0.55], "hi": [0.45, 0.65]}

    with pytest.raises(ValueError, match="not both"):
        figure(data, x="x", y="y", ci="ci", ci_low="lo", ci_high="hi", kind="line")

    with pytest.raises(ValueError, match="provided together"):
        figure(data, x="x", y="y", ci_low="lo", kind="line")

    with pytest.raises(ValueError, match="non-negative"):
        figure({"x": [0, 1], "y": [0.4, 0.6], "ci": [0.05, -0.06]}, x="x", y="y", ci="ci", kind="line")

    with pytest.raises(ValueError, match="only supported"):
        figure(data, x="x", y="y", ci="ci", kind="bar")


def test_distribution_matrix_and_executive_chart_kinds_render():
    histogram = figure({"value": [0.1, 0.2, 0.2, 0.4, 0.5]}, x="value", kind="hist", bins=3)
    assert histogram.ax.get_ylabel() == "Count"
    plt.close(histogram.fig)

    box = figure({"group": ["A", "A", "B", "B"], "value": [0.1, 0.2, 0.3, 0.4]}, x="group", y="value", kind="box")
    assert box.ax.has_data()
    assert box.ax.collections
    assert box.ax.get_legend() is not None
    assert list(box.ax.get_legend()._tarchic_labels) == ["A", "B"]
    plt.close(box.fig)

    violin = figure({"group": ["A", "A", "B", "B"], "value": [0.1, 0.2, 0.3, 0.4]}, x="group", y="value", kind="violin")
    assert violin.ax.get_legend() is not None
    assert list(violin.ax.get_legend()._tarchic_labels) == ["A", "B"]
    plt.close(violin.fig)

    raincloud = figure(
        {"group": ["A"] * 6 + ["B"] * 6, "value": [0.10, 0.15, 0.19, 0.22, 0.27, 0.31, 0.28, 0.34, 0.39, 0.44, 0.46, 0.52]},
        x="group",
        y="value",
        kind="raincloud",
        max_points=4,
    )
    assert raincloud.ax.get_xlabel() == "value"
    assert raincloud.ax.get_ylabel() == "group"
    assert sum(isinstance(collection, PolyCollection) for collection in raincloud.ax.collections) >= 2
    point_collections = [collection for collection in raincloud.ax.collections if isinstance(collection, PathCollection)]
    assert [len(collection.get_offsets()) for collection in point_collections] == [4, 4]
    assert len([patch for patch in raincloud.ax.patches if isinstance(patch, Rectangle)]) == 2
    assert raincloud.ax.get_legend() is not None
    assert list(raincloud.ax.get_legend()._tarchic_labels) == ["A", "B"]
    plt.close(raincloud.fig)

    heatmap = figure(
        {"x": ["A", "B", "A", "B"], "y": ["Low", "Low", "High", "High"], "z": [0.1, 0.2, 0.3, 0.4]},
        x="x",
        y="y",
        z="z",
        kind="heatmap",
        value_labels=True,
    )
    assert len(heatmap.ax.images) == 1
    assert len(heatmap.fig.axes) == 2
    assert heatmap.fig.axes[1].get_ylabel() == "z"
    assert heatmap.fig.axes[1].yaxis.label.get_size() == pytest.approx(heatmap.theme.legend_size_pt)
    plt.close(heatmap.fig)

    contrast_heatmap = figure(
        {"x": ["Dark", "Mid", "Light"], "y": ["Row", "Row", "Row"], "z": [0.0, 0.5, 1.0]},
        x="x",
        y="y",
        z="z",
        kind="heatmap",
        value_labels=True,
        theme={
            "name": "contrast-test",
            "palette": {
                "categorical": ["#101010", "#999999", "#f7f7f7"],
                "continuous": ["#101010", "#999999", "#f7f7f7"],
            },
        },
    )
    assert [text.get_color() for text in contrast_heatmap.ax.texts] == ["#ffffff", "#000000", "#555b64"]
    assert all(hasattr(text, "_tarchic_background_color") for text in contrast_heatmap.ax.texts)
    plt.close(contrast_heatmap.fig)

    corr = figure({"a": [1, 2, 3], "b": [1, 3, 5], "c": [3, 2, 1]}, x=["a", "b", "c"], kind="corr")
    assert len(corr.ax.images) == 1
    assert len(corr.fig.axes) == 2
    assert corr.fig.axes[1].get_ylabel() == "Pearson r"
    plt.close(corr.fig)

    grid = np.linspace(-1.0, 1.0, 5)
    field_x, field_y = np.meshgrid(grid, grid)
    vector_data = {
        "x": field_x.ravel(),
        "y": field_y.ravel(),
        "u": (field_x**2 - 0.25 * field_y).ravel(),
        "v": (-field_y + 0.20 * field_x).ravel(),
    }
    vector = figure(
        vector_data,
        x="x",
        y="y",
        u="u",
        v="v",
        kind="vector_field",
        vector_metric="divergence",
        max_points=12,
        xlabel="x",
        ylabel="y",
    )
    assert any(collection.__class__.__name__ == "Quiver" for collection in vector.ax.collections)
    assert len(vector.fig.axes) == 2
    assert vector.fig.axes[1].get_ylabel() == "Divergence"
    plt.close(vector.fig)

    stream = figure(vector_data, x="x", y="y", u="u", v="v", kind="stream", vector_metric="curl")
    assert any(collection.__class__.__name__ == "LineCollection" for collection in stream.ax.collections)
    assert len(stream.fig.axes) == 2
    assert stream.fig.axes[1].get_ylabel() == "Curl / vorticity"
    plt.close(stream.fig)

    stacked = figure(
        {"x": ["A", "A", "B", "B"], "part": ["p", "q", "p", "q"], "value": [0.1, 0.2, 0.3, -0.1]},
        x="x",
        y="value",
        hue="part",
        kind="stacked_bar",
    )
    low, high = stacked.ax.get_ylim()
    assert low <= 0 <= high
    plt.close(stacked.fig)

    waterfall = figure({"stage": ["A", "B", "C"], "delta": [0.3, -0.1, 0.2]}, x="stage", y="delta", kind="waterfall")
    low, high = waterfall.ax.get_ylim()
    assert low <= 0 <= high
    assert waterfall.ax.get_legend() is not None
    assert list(waterfall.ax.get_legend()._tarchic_labels) == ["Positive delta", "Negative delta"]
    plt.close(waterfall.fig)

    pareto = figure(
        {"cause": ["Minor", "Major", "Moderate"], "count": [4, 12, 7]},
        x="cause",
        y="count",
        kind="pareto",
        reference=80,
    )
    primary_ax, secondary_ax = pareto.ax
    assert primary_ax.get_xticklabels()[0].get_text() == "Major"
    assert secondary_ax.lines[0].get_ydata()[-1] == pytest.approx(100.0)
    assert len(pareto.fig.axes) == 2
    plt.close(pareto.fig)

    dual = figure(
        {"stage": ["Parse", "Align", "Rank"], "failures": [18, 9, 4], "coverage": [0.55, 0.72, 0.91]},
        x="stage",
        y="failures",
        y2="coverage",
        kind="dual_axis",
        ylabel="Failure count",
        y2label="Coverage",
    )
    primary_ax, secondary_ax = dual.ax
    assert primary_ax.get_ylabel() == "Failure count"
    assert secondary_ax.get_ylabel() == "Coverage"
    assert primary_ax.patches
    assert secondary_ax.lines
    plt.close(dual.fig)


def test_scatter3d_renders_grouped_point_cloud_with_bottom_legend():
    bundle = figure(
        {
            "x": [0.0, 0.2, 1.0, 1.2],
            "y": [0.0, 0.1, 0.9, 1.1],
            "z": [0.1, 0.2, 0.8, 0.9],
            "shape": ["Torus", "Torus", "Swiss roll", "Swiss roll"],
        },
        x="x",
        y="y",
        z="z",
        hue="shape",
        kind="scatter3d",
        xlabel="Embedding 1",
        ylabel="Embedding 2",
        zlabel="Embedding 3",
    )
    assert bundle.ax.name == "3d"
    assert bundle.ax.get_zlabel() == "Embedding 3"
    assert bundle.fig.legends
    assert list(bundle.fig.legends[0]._tarchic_labels) == ["Torus", "Swiss roll"]
    x_span = bundle.ax.get_xlim()[1] - bundle.ax.get_xlim()[0]
    y_span = bundle.ax.get_ylim()[1] - bundle.ax.get_ylim()[0]
    z_span = bundle.ax.get_zlim()[1] - bundle.ax.get_zlim()[0]
    assert x_span == pytest.approx(y_span)
    assert x_span == pytest.approx(z_span)
    plt.close(bundle.fig)


def test_scatter3d_legend_has_extra_space_below_projected_axes():
    bundle = figure(
        {
            "x": [0.0, 0.2, 1.0, 1.2],
            "y": [0.0, 0.1, 0.9, 1.1],
            "z": [0.1, 0.2, 0.8, 0.9],
            "shape": ["Torus", "Torus", "Swiss roll", "Swiss roll"],
        },
        x="x",
        y="y",
        z="z",
        hue="shape",
        kind="scatter3d",
        xlabel="Long projected x-axis label",
        ylabel="Long projected y-axis label",
        zlabel="Long projected z-axis label",
    )
    bundle.fig.canvas.draw()
    renderer = bundle.fig.canvas.get_renderer()
    legend_bbox = bundle.fig.legends[0].get_window_extent(renderer)
    projected_axis_boxes = [
        bbox
        for bbox in (
            bundle.ax.xaxis.get_tightbbox(renderer),
            bundle.ax.yaxis.get_tightbbox(renderer),
        )
        if bbox is not None
    ]
    gap = renderer.points_to_pixels(8.0)
    assert min(box.y0 for box in projected_axis_boxes) - legend_bbox.y1 >= gap - 0.75
    for box in projected_axis_boxes:
        assert not _overlaps(legend_bbox, box, pad=gap - 0.75)
    plt.close(bundle.fig)


def test_scatter3d_supports_lighter_points_and_stratified_sampling():
    bundle = figure(
        {
            "x": np.linspace(0.0, 1.0, 20),
            "y": np.linspace(0.0, 1.0, 20),
            "z": np.linspace(0.0, 1.0, 20),
            "shape": ["Torus"] * 10 + ["Swiss roll"] * 10,
        },
        x="x",
        y="y",
        z="z",
        hue="shape",
        kind="scatter3d",
        point_size=5.5,
        point_alpha=0.42,
        max_points=6,
    )
    assert sum(len(collection._offsets3d[0]) for collection in bundle.ax.collections) == 6
    assert [collection.get_sizes()[0] for collection in bundle.ax.collections] == [pytest.approx(5.5), pytest.approx(5.5)]
    assert [collection.get_alpha() for collection in bundle.ax.collections] == [pytest.approx(0.42), pytest.approx(0.42)]
    assert list(bundle.fig.legends[0]._tarchic_labels) == ["Torus", "Swiss roll"]
    plt.close(bundle.fig)


def test_scatter3d_projects_high_dimensional_feature_columns_with_pca():
    t = np.linspace(0.0, 2.0 * np.pi, 18, endpoint=False)
    data = {
        "f0": np.cos(t).tolist(),
        "f1": np.sin(t).tolist(),
        "f2": (0.35 * np.cos(2.0 * t)).tolist(),
        "f3": (0.20 * np.sin(3.0 * t)).tolist(),
        "f4": np.linspace(-1.0, 1.0, len(t)).tolist(),
        "f5": (np.cos(t) + 0.4 * np.sin(t)).tolist(),
        "shape": ["Torus"] * 9 + ["Swiss roll"] * 9,
    }
    bundle = figure(
        data,
        x=["f0", "f1", "f2", "f3", "f4", "f5"],
        hue="shape",
        kind="scatter3d",
        pca_components=4,
    )
    pca_info = bundle.ax._tarchic_pca
    assert pca_info["n_components"] == 4
    assert pca_info["display_components"] == 3
    assert pca_info["n_features"] == 6
    assert len(pca_info["explained_variance_ratio"]) == 4
    assert bundle.ax.get_xlabel().startswith("PC1")
    assert bundle.ax.get_ylabel().startswith("PC2")
    assert bundle.ax.get_zlabel().startswith("PC3")
    assert any("PCA projected 6 features to 4 components" in note for note in bundle.notes)
    assert list(bundle.fig.legends[0]._tarchic_labels) == ["Torus", "Swiss roll"]
    plt.close(bundle.fig)


def test_scatter_projects_direct_high_dimensional_matrix_with_pca():
    t = np.linspace(-1.0, 1.0, 12)
    matrix = np.column_stack([t, t**2, np.sin(3.0 * t), np.cos(2.0 * t)])
    bundle = figure(x=matrix, kind="scatter", pca_components=2)
    assert bundle.ax._tarchic_pca["n_features"] == 4
    assert bundle.ax.get_xlabel().startswith("PC1")
    assert bundle.ax.get_ylabel().startswith("PC2")
    assert sum(len(collection.get_offsets()) for collection in bundle.ax.collections) == len(t)
    plt.close(bundle.fig)


def test_sankey_renders_grouped_flow_ribbons_with_bottom_legend():
    bundle = figure(
        {
            "source": ["Raw", "Raw", "QC", "QC", "Model", "Model"],
            "target": ["QC", "Discarded", "Model", "Discarded", "Validated", "Review"],
            "value": [80, 20, 62, 18, 48, 14],
            "class": ["Retained", "Excluded", "Retained", "Excluded", "Retained", "Review"],
        },
        x="source",
        y="target",
        z="value",
        hue="class",
        kind="sankey",
        width="full",
        annotation_bar=True,
    )
    assert not bundle.ax.axison
    assert any(isinstance(patch, PathPatch) for patch in bundle.ax.patches)
    assert any(isinstance(patch, Rectangle) for patch in bundle.ax.patches)
    assert bundle.fig.legends
    assert list(bundle.fig.legends[0]._tarchic_labels) == ["Retained", "Excluded", "Review"]
    assert any(text.get_text() == "80" for text in bundle.ax.texts)
    plt.close(bundle.fig)


def test_sankey_layers_connects_to_api_renders_and_labels_flows():
    bundle = figure(
        kind="sankey",
        layers=[["Raw"], ["QC", "Discarded"], ["Model", "Review"], ["Validated"]],
        connects_to={
            "Raw": {
                "QC": {"value": 80, "hue": "Retained"},
                "Discarded": {"value": 20, "hue": "Excluded"},
            },
            "QC": {
                "Model": (62, "Retained"),
                "Review": (18, "Review"),
            },
            "Model": {"Validated": {"count": 48, "class": "Retained"}},
            "Review": {"Validated": {"weight": 14, "group": "Review"}},
        },
        width="full",
        annotation_bar=True,
    )
    assert not bundle.ax.axison
    assert any(isinstance(patch, PathPatch) for patch in bundle.ax.patches)
    assert any(text.get_text() == "Raw" for text in bundle.ax.texts)
    assert any(text.get_text() == "80" for text in bundle.ax.texts)
    assert bundle.fig.legends
    assert list(bundle.fig.legends[0]._tarchic_labels) == ["Retained", "Excluded", "Review"]
    plt.close(bundle.fig)


def test_sankey_dense_categories_keep_boxes_and_labels_separated():
    qc_nodes = [f"QC bucket {index}" for index in range(9)]
    layers = [["Raw assay"], qc_nodes, ["Feature bank", "Manual review", "Batch holdout"], ["Validated", "Excluded"]]
    connects_to = {
        "Raw assay": {
            node: {"value": 8 + index, "hue": "Review" if index % 3 == 0 else "Retained"}
            for index, node in enumerate(qc_nodes)
        }
    }
    for index, node in enumerate(qc_nodes):
        target = ["Feature bank", "Manual review", "Batch holdout"][index % 3]
        connects_to[node] = {target: {"value": 6 + index, "hue": "Review" if index % 3 == 0 else "Retained"}}
    connects_to["Feature bank"] = {"Validated": {"value": 54, "hue": "Retained"}}
    connects_to["Manual review"] = {
        "Validated": {"value": 19, "hue": "Review"},
        "Excluded": {"value": 4, "hue": "Excluded"},
    }
    connects_to["Batch holdout"] = {"Excluded": {"value": 25, "hue": "Excluded"}}

    bundle = figure(kind="sankey", layers=layers, connects_to=connects_to, width="full", annotation_bar=True)
    bundle.fig.canvas.draw()
    renderer = bundle.fig.canvas.get_renderer()
    node_boxes = {
        getattr(patch, "_tarchic_sankey_node"): patch.get_window_extent(renderer)
        for patch in bundle.ax.patches
        if isinstance(patch, Rectangle) and getattr(patch, "_tarchic_sankey_node", None) is not None
    }
    label_boxes = {
        getattr(text, "_tarchic_sankey_node"): text.get_window_extent(renderer)
        for text in bundle.ax.texts
        if getattr(text, "_tarchic_sankey_node", None) is not None
    }
    value_boxes = [
        text.get_window_extent(renderer).expanded(1.02, 1.08)
        for text in bundle.ax.texts
        if getattr(text, "_tarchic_sankey_value_label", False)
    ]

    boxes = list(node_boxes.values())
    for index, left_box in enumerate(boxes):
        for right_box in boxes[index + 1 :]:
            assert not _overlaps(left_box, right_box, pad=renderer.points_to_pixels(0.5))
    text_boxes = list(label_boxes.values())
    for index, left_box in enumerate(text_boxes):
        for right_box in text_boxes[index + 1 :]:
            assert not _overlaps(left_box, right_box, pad=renderer.points_to_pixels(0.5))
    for node, label_box in label_boxes.items():
        assert _contains(node_boxes[node], label_box, pad=0.0)
        assert all(
            not _overlaps(label_box, node_box, pad=renderer.points_to_pixels(0.5))
            for other_node, node_box in node_boxes.items()
            if other_node != node
        )
    for index, left_box in enumerate(value_boxes):
        for right_box in value_boxes[index + 1 :]:
            assert not _overlaps(left_box, right_box, pad=renderer.points_to_pixels(0.5))
        assert all(not _overlaps(left_box, node_box, pad=renderer.points_to_pixels(0.5)) for node_box in node_boxes.values())
    plt.close(bundle.fig)


def test_sankey_internal_labels_do_not_clash_with_validated_layer():
    bundle = figure(
        kind="sankey",
        layers=[["Raw assay"], ["Review queue", "Fast path"], ["Model fit", "Manual audit"], ["Validated space", "Rejected"]],
        connects_to={
            "Raw assay": {
                "Review queue": {"value": 42, "hue": "Review"},
                "Fast path": {"value": 58, "hue": "Retained"},
            },
            "Review queue": {
                "Model fit": {"value": 30, "hue": "Review"},
                "Manual audit": {"value": 12, "hue": "Review"},
            },
            "Fast path": {"Model fit": {"value": 58, "hue": "Retained"}},
            "Model fit": {"Validated space": {"value": 82, "hue": "Retained"}},
            "Manual audit": {
                "Validated space": {"value": 5, "hue": "Review"},
                "Rejected": {"value": 7, "hue": "Excluded"},
            },
        },
        width="full",
        annotation_bar=True,
    )
    bundle.fig.canvas.draw()
    renderer = bundle.fig.canvas.get_renderer()
    node_boxes = {
        getattr(patch, "_tarchic_sankey_node"): patch.get_window_extent(renderer)
        for patch in bundle.ax.patches
        if isinstance(patch, Rectangle) and getattr(patch, "_tarchic_sankey_node", None) is not None
    }
    label_boxes = {
        getattr(text, "_tarchic_sankey_node"): text.get_window_extent(renderer)
        for text in bundle.ax.texts
        if getattr(text, "_tarchic_sankey_node", None) is not None
    }
    value_boxes = {
        text.get_text(): text.get_window_extent(renderer).expanded(1.02, 1.08)
        for text in bundle.ax.texts
        if getattr(text, "_tarchic_sankey_value_label", False)
    }
    all_value_boxes = [
        text.get_window_extent(renderer).expanded(1.02, 1.08)
        for text in bundle.ax.texts
        if getattr(text, "_tarchic_sankey_value_label", False)
    ]

    for node in ("Review queue", "Model fit", "Validated space"):
        assert _contains(node_boxes[node], label_boxes[node], pad=0.0)
    assert not _overlaps(label_boxes["Review queue"], node_boxes["Validated space"], pad=renderer.points_to_pixels(0.5))
    assert not _overlaps(label_boxes["Model fit"], node_boxes["Validated space"], pad=renderer.points_to_pixels(0.5))
    assert not _overlaps(value_boxes["82"], node_boxes["Review queue"], pad=renderer.points_to_pixels(0.5))
    assert not _overlaps(value_boxes["82"], node_boxes["Model fit"], pad=renderer.points_to_pixels(0.5))
    assert not _overlaps(value_boxes["82"], node_boxes["Validated space"], pad=renderer.points_to_pixels(0.5))
    for index, left_box in enumerate(all_value_boxes):
        for right_box in all_value_boxes[index + 1 :]:
            assert not _overlaps(left_box, right_box, pad=renderer.points_to_pixels(0.5))
    plt.close(bundle.fig)


def test_sankey_side_queue_avoids_main_bypass_flow_band():
    bundle = figure(
        kind="sankey",
        layers=[
            ["Raw assays"],
            ["QC pass", "Low signal", "Metadata issue"],
            ["Feature bank", "Batch holdout", "Manual review"],
            ["Model fit", "Expert audit"],
            ["Review queue"],
            ["Validated", "Excluded"],
        ],
        connects_to={
            "Raw assays": {
                "QC pass": {"value": 420, "hue": "Retained"},
                "Low signal": {"value": 46, "hue": "Excluded"},
                "Metadata issue": {"value": 22, "hue": "Excluded"},
            },
            "QC pass": {
                "Feature bank": {"value": 318, "hue": "Retained"},
                "Batch holdout": {"value": 54, "hue": "Held out"},
                "Manual review": {"value": 48, "hue": "Review"},
            },
            "Feature bank": {
                "Model fit": (254, "Retained"),
                "Expert audit": (64, "Review"),
            },
            "Model fit": {
                "Validated": {"count": 206, "class": "Retained"},
                "Review queue": {"count": 48, "class": "Review"},
            },
            "Review queue": {
                "Validated": {"weight": 31, "group": "Retained"},
                "Excluded": {"weight": 17, "group": "Excluded"},
            },
        },
        width="full",
        annotation_bar=True,
    )
    review_box = next(
        patch.get_bbox()
        for patch in bundle.ax.patches
        if isinstance(patch, Rectangle) and getattr(patch, "_tarchic_sankey_node", None) == "Review queue"
    )
    main_ribbon = next(
        patch
        for patch in bundle.ax.patches
        if isinstance(patch, PathPatch)
        and getattr(patch, "_tarchic_sankey_source", None) == "Model fit"
        and getattr(patch, "_tarchic_sankey_target", None) == "Validated"
    )

    source_x = next(
        patch.get_bbox().x1
        for patch in bundle.ax.patches
        if isinstance(patch, Rectangle) and getattr(patch, "_tarchic_sankey_node", None) == "Model fit"
    )
    target_x = next(
        patch.get_bbox().x0
        for patch in bundle.ax.patches
        if isinstance(patch, Rectangle) and getattr(patch, "_tarchic_sankey_node", None) == "Validated"
    )
    review_x = (review_box.x0 + review_box.x1) / 2.0
    t = (review_x - source_x) / (target_x - source_x)
    local_main_bottom = (1.0 - t) * getattr(main_ribbon, "_tarchic_sankey_source_bottom") + t * getattr(
        main_ribbon, "_tarchic_sankey_target_bottom"
    )

    assert review_box.y1 < local_main_bottom - 0.012
    plt.close(bundle.fig)


def test_scientific_guardrails_raise_on_missing_or_invalid_inputs():
    with pytest.raises(ValueError, match="requires z"):
        figure({"x": ["A"], "y": ["B"]}, x="x", y="y", kind="heatmap")

    with pytest.raises(ValueError, match="requires z"):
        figure({"x": [0.0], "y": [0.0]}, x="x", y="y", kind="scatter3d")

    with pytest.raises(ValueError, match="requires z"):
        figure({"source": ["A"], "target": ["B"]}, x="source", y="target", kind="sankey")

    with pytest.raises(ValueError, match="requires u"):
        figure({"x": [0.0], "y": [0.0], "v": [1.0]}, x="x", y="y", v="v", kind="vector_field")

    with pytest.raises(ValueError, match="complete rectangular"):
        figure(
            {"x": [0.0, 1.0, 0.0], "y": [0.0, 0.0, 1.0], "u": [1.0, 1.0, 1.0], "v": [0.0, 0.0, 0.0]},
            x="x",
            y="y",
            u="u",
            v="v",
            kind="vector_field",
            vector_metric="curl",
        )

    with pytest.raises(ValueError, match="non-negative"):
        figure({"source": ["A"], "target": ["B"], "value": [-1.0]}, x="source", y="target", z="value", kind="sankey")

    with pytest.raises(ValueError, match="acyclic"):
        figure({"source": ["A", "B"], "target": ["B", "A"], "value": [1.0, 1.0]}, x="source", y="target", z="value", kind="sankey")

    with pytest.raises(ValueError, match="layers must include every Sankey node"):
        figure(kind="sankey", layers=[["A"]], connects_to={"A": {"B": 1.0}})

    with pytest.raises(ValueError, match="move to a later layer"):
        figure(kind="sankey", layers=[["A"], ["B"]], connects_to={"B": {"A": 1.0}})

    with pytest.raises(ValueError, match="requires hue"):
        figure({"x": ["A"], "y": [1.0]}, x="x", y="y", kind="stacked_bar")

    with pytest.raises(ValueError, match="requires y2"):
        figure({"x": ["A"], "y": [1.0]}, x="x", y="y", kind="dual_axis")

    with pytest.raises(ValueError, match="non-negative"):
        figure({"x": ["A"], "y": [-1.0]}, x="x", y="y", kind="pareto")

    with pytest.raises(ValueError, match="non-finite"):
        figure({"x": ["A", "B"], "y": [1.0, float("nan")]}, x="x", y="y", kind="bar")

    with pytest.raises(ValueError, match="PCA projection is supported only"):
        figure({"f0": [0.0, 1.0], "f1": [1.0, 0.0]}, x=["f0", "f1"], kind="line", pca_components=2)

    with pytest.raises(ValueError, match="use at least 3 components"):
        figure(np.ones((4, 4)), kind="scatter3d", pca=True, pca_components=2)

    with pytest.raises(ValueError, match="exceeds the PCA limit"):
        figure(np.ones((4, 3)), kind="scatter", pca=True, pca_components=5)


def test_bar_zero_baseline_is_default():
    bundle = figure({"x": ["A", "B"], "y": [10.0, 12.0]}, x="x", y="y", kind="bar")
    low, high = bundle.ax.get_ylim()
    assert low <= 0 <= high
    plt.close(bundle.fig)


def test_highlight_label_mutes_non_highlighted_series():
    bundle = figure(
        {
            "x": [1, 2, 1, 2],
            "y": [0.4, 0.6, 0.5, 0.7],
            "group": ["Base", "Base", "Tarchic", "Tarchic"],
        },
        x="x",
        y="y",
        hue="group",
        kind="line",
        highlight_label="Tarchic",
    )
    alphas = {line.get_label(): line.get_alpha() for line in bundle.ax.lines}
    assert alphas["Tarchic"] == 1.0
    assert alphas["Base"] == 0.5
    plt.close(bundle.fig)


def test_highlight_label_mutes_non_highlighted_scatter_classes():
    labels = ["Basal shell", "Invasive front", "Hypoxic core", "Migratory strand"]
    bundle = figure(
        {
            "x": [point for _label in labels for point in [0.1, 0.2, 0.3]],
            "y": [value for index, _label in enumerate(labels) for value in [index + 0.1, index + 0.2, index + 0.3]],
            "group": [label for label in labels for _point in [0.1, 0.2, 0.3]],
        },
        x="x",
        y="y",
        hue="group",
        kind="scatter",
        highlight_label="Invasive front",
    )
    alphas = {collection.get_label(): collection.get_alpha() for collection in bundle.ax.collections}
    assert alphas["Invasive front"] == 1.0
    assert alphas["Basal shell"] == 0.5
    assert alphas["Hypoxic core"] == 0.5
    assert alphas["Migratory strand"] == 0.5
    plt.close(bundle.fig)


def test_direct_label_keeps_legend_for_grouped_line():
    bundle = figure(
        {
            "x": [1, 2, 1, 2],
            "y": [0.4, 0.6, 0.5, 0.7],
            "group": ["Base", "Base", "Tarchic", "Tarchic"],
        },
        x="x",
        y="y",
        hue="group",
        kind="line",
        direct_label=True,
    )
    assert bundle.ax.get_legend() is not None
    assert list(bundle.ax.get_legend()._tarchic_labels) == ["Base", "Tarchic"]
    assert any(text.get_text() == "Tarchic" for text in bundle.ax.texts)
    plt.close(bundle.fig)


def test_highlight_label_mutes_non_highlighted_grouped_bars():
    bundle = figure(
        {
            "x": ["A", "B", "A", "B"],
            "y": [0.4, 0.6, 0.5, 0.7],
            "group": ["Base", "Base", "Tarchic", "Tarchic"],
        },
        x="x",
        y="y",
        hue="group",
        kind="bar",
        highlight_label="Tarchic",
    )
    base_bars = [patch for patch in bundle.ax.patches if patch.get_alpha() == 0.5]
    highlighted_bars = [patch for patch in bundle.ax.patches if patch.get_alpha() == 1.0]
    assert len(base_bars) == 2
    assert len(highlighted_bars) == 2
    plt.close(bundle.fig)


def test_grouped_bar_hatches_render_by_group():
    bundle = figure(
        {
            "x": ["PB", "AX", "PB", "AX"],
            "y": [0.61, 0.74, 0.78, 0.91],
            "metric": ["RMSD", "RMSD", "RMSD + valid", "RMSD + valid"],
        },
        x="x",
        y="y",
        hue="metric",
        kind="bar",
        hatch=True,
    )
    hatches = [patch.get_hatch() for patch in bundle.ax.patches]
    assert any(hatches)
    assert len(set(hatches)) >= 2
    plt.close(bundle.fig)


def test_inputs_accept_direct_vectors_frames_records_and_arrays():
    direct = figure(x=np.array([0, 1, 2]), y=np.array([0.1, 0.25, 0.4]), kind="line")
    assert direct.ax.has_data()
    plt.close(direct.fig)

    class FakeFrame:
        columns = ["x", "y", "group"]

        def __getitem__(self, key):
            return {"x": [0, 1, 2], "y": [0.2, 0.3, 0.5], "group": ["A", "A", "B"]}[key]

    frame = figure(FakeFrame(), x="x", y="y", hue="group", kind="scatter")
    assert frame.ax.collections
    plt.close(frame.fig)

    records = figure([{"x": "A", "y": 0.2}, {"x": "B", "y": 0.5}], x="x", y="y", kind="bar")
    assert len(records.ax.patches) == 2
    plt.close(records.fig)

    matrix = np.array([[0.0, 0.2, 1.0], [1.0, 0.4, 1.0], [2.0, 0.7, 2.0]])
    positional = figure(matrix, x=0, y=1, hue=2, kind="scatter")
    assert positional.ax.collections
    plt.close(positional.fig)

    structured = np.array([(0.0, 0.2), (1.0, 0.4), (2.0, 0.7)], dtype=[("step", "f8"), ("score", "f8")])
    named_array = figure(structured, x="step", y="score", kind="line")
    assert named_array.ax.has_data()
    plt.close(named_array.fig)


def test_input_errors_and_warnings_are_clear():
    with pytest.warns(UserWarning, match="flattening to 1D"):
        flattened = figure(x=np.array([[0], [1], [2]]), y=[0.2, 0.4, 0.6], kind="line")
    plt.close(flattened.fig)

    with pytest.raises(ValueError, match="x='missing'.*Available columns: 'x', 'y'"):
        figure({"x": [1, 2], "y": [0.3, 0.4]}, x="missing", y="y")

    with pytest.raises(ValueError, match="x='x' looks like a column name, but no data was provided"):
        figure(x="x", y=[0.3, 0.4])

    with pytest.raises(ValueError, match="Input lengths must match.*x=2, y=3"):
        figure(x=[1, 2], y=[0.2, 0.3, 0.4], kind="line")

    with pytest.raises(ValueError, match="x must resolve to a 1D sequence.*column index"):
        figure(x=np.array([[0, 1], [2, 3]]), y=[0.2, 0.4], kind="line")


def test_pair_diagnostics_renders_grid():
    data = {
        "rmsd": [0.18, 0.24, 0.31, 0.42, 0.53, 0.61],
        "energy": [-2.4, -2.1, -1.7, -1.2, -0.6, -0.3],
        "torsions": [2, 3, 4, 5, 6, 7],
        "set": ["A", "A", "A", "B", "B", "B"],
    }
    bundle = pair_diagnostics(data, columns=["rmsd", "energy", "torsions"], hue="set")
    assert bundle.ax.shape == (3, 3)
    assert bundle.ax[0, 0].lines
    assert bundle.ax[1, 0].collections
    plt.close(bundle.fig)


def test_trajectory_grid_renders_context_and_focus():
    rows = ["Ligand A", "Ligand B"]
    steps = ["noise", "align", "dock"]
    data = {"sample": [], "stage": [], "x": [], "y": [], "fragment": []}
    for row_index, row in enumerate(rows):
        base = np.array([[0.0, 0.0], [0.25, 0.12], [0.48, -0.06], [0.72, 0.08]])
        for step_index, step in enumerate(steps):
            shifted = base + np.array([0.12 * step_index, 0.18 * row_index])
            for point_index, point in enumerate(shifted):
                data["sample"].append(row)
                data["stage"].append(step)
                data["x"].append(point[0])
                data["y"].append(point[1])
                data["fragment"].append(f"F{point_index % 2}")
    context = {
        "sample": [row for row in rows for _ in range(8)],
        "x": [np.cos(angle) * 0.9 for _row in rows for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False)],
        "y": [np.sin(angle) * 0.55 for row_index, _row in enumerate(rows) for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False)],
    }
    bundle = trajectory_grid(data, row="sample", step="stage", x="x", y="y", hue="fragment", context=context)
    assert bundle.ax.shape == (2, 3)
    assert all(ax.collections for ax in bundle.ax.flat)
    plt.close(bundle.fig)


def test_vector_field_grid_renders_equal_sized_tiles_with_shared_colorbar():
    grid = np.linspace(-1.0, 1.0, 5)
    field_x, field_y = np.meshgrid(grid, grid)
    data = {"tile": [], "x": [], "y": [], "u": [], "v": []}
    fields = {
        "Source": (field_x, field_y),
        "Vortex": (-field_y, field_x),
        "Saddle": (field_x, -field_y),
        "Shear": (np.ones_like(field_x), field_x),
    }
    for label, (u_values, v_values) in fields.items():
        data["tile"].extend([label] * field_x.size)
        data["x"].extend(field_x.ravel())
        data["y"].extend(field_y.ravel())
        data["u"].extend(u_values.ravel())
        data["v"].extend(v_values.ravel())

    bundle = vector_field_grid(
        data,
        tile="tile",
        x="x",
        y="y",
        u="u",
        v="v",
        columns=2,
        vector_metric="magnitude",
        max_points=12,
    )
    assert bundle.ax.shape == (2, 2)
    assert len(bundle.fig.axes) == 5
    assert bundle.fig.axes[-1].get_ylabel() == "Vector magnitude"
    bundle.fig.canvas.draw()
    visible_axes = [ax for ax in bundle.ax.flat if ax.get_visible()]
    sizes = [ax.get_position().bounds[2:4] for ax in visible_axes]
    fig_width, fig_height = bundle.fig.get_size_inches()
    for width, height in sizes:
        assert width == pytest.approx(sizes[0][0])
        assert height == pytest.approx(sizes[0][1])
        assert width * fig_width == pytest.approx(height * fig_height, rel=0.02)
    x_limits = [ax.get_xlim() for ax in visible_axes]
    y_limits = [ax.get_ylim() for ax in visible_axes]
    assert all(limit == pytest.approx(x_limits[0]) for limit in x_limits)
    assert all(limit == pytest.approx(y_limits[0]) for limit in y_limits)
    plt.close(bundle.fig)


def _overlaps(left, right, *, pad):
    return not (
        left.x1 + pad <= right.x0
        or right.x1 + pad <= left.x0
        or left.y1 + pad <= right.y0
        or right.y1 + pad <= left.y0
    )


def _contains(outer, inner, *, pad):
    return inner.x0 >= outer.x0 + pad and inner.x1 <= outer.x1 - pad and inner.y0 >= outer.y0 + pad and inner.y1 <= outer.y1 - pad


def _bbox_union(boxes):
    boxes = list(boxes)
    return Bbox.from_extents(
        min(box.x0 for box in boxes),
        min(box.y0 for box in boxes),
        max(box.x1 for box in boxes),
        max(box.y1 for box in boxes),
    )
