"""Public plotting API."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.transforms import Bbox

from .colors import contrast_text_color
from .style import apply_camera_ready_style, apply_dual_axis_style, set_theme_cycle
from .theme import Theme, load_theme
from .venues import figure_size


_FIGURE_LEGEND_X_AXIS_GAP_PT = 1.25
_FIGURE_3D_LEGEND_AXIS_GAP_PT = 8.0
_FIGURE_EDGE_PAD_PX = 8.0
_MAX_FIGURE_LEGEND_COLUMNS = 5
_MAX_FIGURE_LEGEND_BOTTOM = 0.82
_BAR_STYLE_KEYS = {
    "alpha",
    "bar_decoration",
    "color",
    "decoration",
    "edgecolor",
    "facecolor",
    "hatch",
    "label",
    "legend",
    "legend_label",
    "line_color",
    "linestyle",
    "linewidth",
    "show_legend",
    "zorder",
}
_BAR_STYLE_LEGEND_KEYS = {"legend", "legend_label", "label", "show_legend"}
_BAR_STYLE_VISUAL_LEGEND_KEYS = {
    "bar_decoration",
    "color",
    "decoration",
    "edgecolor",
    "facecolor",
    "hatch",
    "line_color",
    "linestyle",
    "linewidth",
}


@dataclass
class FigureBundle:
    fig: Any
    ax: Any
    theme: Theme
    venue: str
    notes: list[str]

    def save(self, path: str | Path, *, dpi: int = 600) -> Path:
        return save(self.fig, path, dpi=dpi)


def figure(
    data: Any = None,
    *,
    x: Any | None = None,
    y: Any | None = None,
    y2: Any | None = None,
    hue: Any | None = None,
    error_y: Any | None = None,
    ci: Any | None = None,
    ci_low: Any | None = None,
    ci_high: Any | None = None,
    ci_alpha: float = 0.16,
    ci_label: str | bool | None = None,
    z: Any | None = None,
    u: Any | None = None,
    v: Any | None = None,
    features: Any | None = None,
    pca: bool = False,
    pca_components: int | None = None,
    kind: str = "line",
    venue: str = "neurips26",
    width: str = "column",
    aspect: float = 0.68,
    theme: str | Theme | dict[str, Any] | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    zlabel: str | None = None,
    y2label: str | None = None,
    title: str | bool | None = None,
    legend: bool = True,
    bar_decoration: str | list[str] | tuple[str, ...] | None = None,
    bar_style: Any | None = None,
    hatch: bool | str | list[str] | tuple[str, ...] | dict[Any, str] | None = None,
    value_labels: bool = False,
    annotation_bar: bool = False,
    reference: float | None = None,
    reference_label: str | bool | None = None,
    reference_style: Mapping[str, Any] | None = None,
    table_columns: list[Any] | tuple[Any, ...] | None = None,
    bins: int | str = 20,
    zero_baseline: bool | None = None,
    highlight_label: Any | None = None,
    highlight_alpha: float = 1.0,
    muted_alpha: float = 0.5,
    direct_label: bool = False,
    show_points: bool = True,
    point_size: float | None = None,
    point_alpha: float | None = None,
    max_points: int | None = None,
    vector_metric: str | None = None,
    streamlines: bool = False,
    normalize_vectors: bool = False,
    pareto_sort: bool = True,
    layers: Any | None = None,
    connects_to: Any | None = None,
) -> FigureBundle:
    resolved_theme = load_theme(theme)
    kind_key = kind.lower().strip()
    sankey_layer_mode = kind_key in {"sankey", "sankey_diagram"} and (layers is not None or connects_to is not None)
    pca_mode = bool(pca or pca_components is not None or features is not None)
    if pca_mode and kind_key not in {"scatter", "scatter3d", "scatter_3d", "3d_scatter"}:
        raise ValueError("PCA projection is supported only for kind='scatter' or kind='scatter3d'.")
    if x is None and not sankey_layer_mode and not pca_mode:
        raise ValueError("x is required unless kind='sankey' is called with layers/connects_to.")
    fig = plt.figure(figsize=figure_size(venue, width=width, aspect=aspect))
    projection = "3d" if kind_key in {"scatter3d", "scatter_3d", "3d_scatter"} else None
    ax = fig.add_subplot(111, projection=projection)
    set_theme_cycle(ax, resolved_theme)

    sankey_explicit_layers = None
    pca_info = None
    if sankey_layer_mode:
        x_values, y_values, z_values, hue_values, sankey_explicit_layers = _sankey_edges_from_layer_spec(layers, connects_to)
        y2_values = []
        u_values = None
        v_values = None
        error_values = None
        ci_values = None
        ci_low_values = None
        ci_high_values = None
    elif pca_mode:
        display_components = 3 if kind_key in {"scatter3d", "scatter_3d", "3d_scatter"} else 2
        projection, pca_info = _pca_projection(
            data,
            features if features is not None else x,
            hue=hue,
            n_components=pca_components,
            display_components=display_components,
        )
        x_values = projection[:, 0].tolist()
        y_values = projection[:, 1].tolist()
        z_values = projection[:, 2].tolist() if display_components == 3 else None
        y2_values = []
        hue_values = _column(data, hue, role="hue") if hue is not None else None
        u_values = None
        v_values = None
        error_values = None
        ci_values = None
        ci_low_values = None
        ci_high_values = None
    else:
        x_values = _column(data, x, role="x")
        y_values = _column(data, y, role="y") if y is not None else []
        y2_values = _column(data, y2, role="y2") if y2 is not None else []
        hue_values = _column(data, hue, role="hue") if hue is not None else None
        u_values = _column(data, u, role="u") if u is not None else None
        v_values = _column(data, v, role="v") if v is not None else None
        error_values = _column(data, error_y, role="error_y") if error_y is not None else None
        ci_values = _column(data, ci, role="ci") if ci is not None else None
        ci_low_values = _column(data, ci_low, role="ci_low") if ci_low is not None else None
        ci_high_values = _column(data, ci_high, role="ci_high") if ci_high is not None else None
        z_values = _column(data, z, role="z") if z is not None else None
    confidence_requested = any(values is not None for values in (ci_values, ci_low_values, ci_high_values))
    if confidence_requested:
        _validate_confidence_request(
            kind_key,
            ci_values=ci_values,
            ci_low_values=ci_low_values,
            ci_high_values=ci_high_values,
        )
    _validate_lengths(
        kind_key,
        {
            "x": x_values,
            "y": y_values if y is not None or pca_mode else None,
            "y2": y2_values if y2 is not None else None,
            "hue": hue_values,
            "u": u_values,
            "v": v_values,
            "error_y": error_values,
            "ci": ci_values,
            "ci_low": ci_low_values,
            "ci_high": ci_high_values,
            "z": z_values if z is not None or (pca_mode and z_values is not None) else None,
        },
    )
    notes: list[str] = []
    bar_annotations = bool(value_labels or annotation_bar)
    ci_alpha_value = _validate_ci_alpha(ci_alpha) if confidence_requested else 0.16

    if kind_key in {"scatter3d", "scatter_3d", "3d_scatter"}:
        if not pca_mode:
            _require_y(y, kind_key)
            _require_z(z, kind_key)
        _plot_scatter3d(
            ax,
            x_values,
            y_values,
            z_values,
            hue_values,
            resolved_theme,
            highlight_label=highlight_label,
            highlight_alpha=highlight_alpha,
            muted_alpha=muted_alpha,
            point_size=point_size,
            point_alpha=point_alpha,
            max_points=max_points,
        )
        ax.set_xlabel(xlabel if xlabel is not None else _pca_axis_label(pca_info, 0) or _label_from_key(x))
        ax.set_ylabel(ylabel if ylabel is not None else _pca_axis_label(pca_info, 1) or _label_from_key(y))
        ax.set_zlabel(zlabel if zlabel is not None else _pca_axis_label(pca_info, 2) or _label_from_key(z))
        _apply_3d_style(ax, resolved_theme, venue=venue, title=title, legend=legend)
        if pca_info is not None:
            ax._tarchic_pca = pca_info
            notes.append(_pca_note(pca_info, display_components=3))
        notes.append("scatter3d uses equalized 3D limits, lighter default markers, and a bottom legend for categorical hue values.")
        return FigureBundle(fig=fig, ax=ax, theme=resolved_theme, venue=venue, notes=notes)
    elif kind_key in {"sankey", "sankey_diagram"}:
        if not sankey_layer_mode:
            _require_y(y, kind_key)
            _require_z(z, kind_key)
        _plot_sankey(
            ax,
            x_values,
            y_values,
            z_values,
            hue_values,
            resolved_theme,
            value_labels=bar_annotations,
            highlight_label=highlight_label,
            highlight_alpha=highlight_alpha,
            muted_alpha=muted_alpha,
            explicit_layers=sankey_explicit_layers,
        )
        _apply_sankey_style(ax, resolved_theme, title=title, legend=legend)
        notes.append("sankey uses x/y/z edge tables or layers/connects_to declarations for source-target flow diagrams.")
        return FigureBundle(fig=fig, ax=ax, theme=resolved_theme, venue=venue, notes=notes)
    elif kind_key in {"pareto", "pareto_chart"}:
        _require_y(y, kind_key)
        ax2 = _plot_pareto(
            ax,
            x_values,
            y_values,
            resolved_theme,
            bar_label=ylabel if ylabel is not None else _label_from_key(y) or "Value",
            line_label=y2label if y2label is not None else "Cumulative share",
            value_labels=bar_annotations,
            reference=reference,
            reference_label=reference_label,
            reference_style=reference_style,
            sort=pareto_sort,
        )
        if xlabel is not None or x is not None:
            ax.set_xlabel(xlabel if xlabel is not None else _label_from_key(x))
        ax.set_ylabel(ylabel if ylabel is not None else _label_from_key(y))
        ax2.set_ylabel(y2label if y2label is not None else "Cumulative share (%)")
        apply_dual_axis_style(ax, ax2, theme=resolved_theme, venue=venue, title=title, legend=legend)
        notes.append("pareto sorts categories by contribution and plots cumulative share on a secondary axis.")
        return FigureBundle(fig=fig, ax=(ax, ax2), theme=resolved_theme, venue=venue, notes=notes)
    elif kind_key in {"dual_axis", "dual-axis", "dual"}:
        _require_y(y, kind_key)
        _require_y2(y2, kind_key)
        ax2 = _plot_dual_axis(
            ax,
            x_values,
            y_values,
            y2_values,
            resolved_theme,
            bar_label=ylabel if ylabel is not None else _label_from_key(y) or "Primary",
            line_label=y2label if y2label is not None else _label_from_key(y2) or "Secondary",
            bar_decoration=bar_decoration,
            bar_style=bar_style,
            hatch=hatch,
            value_labels=bar_annotations,
            reference=reference,
            reference_label=reference_label,
            reference_style=reference_style,
            zero_baseline=_uses_zero_baseline("bar", zero_baseline),
        )
        if xlabel is not None or x is not None:
            ax.set_xlabel(xlabel if xlabel is not None else _label_from_key(x))
        ax.set_ylabel(ylabel if ylabel is not None else _label_from_key(y))
        ax2.set_ylabel(y2label if y2label is not None else _label_from_key(y2))
        apply_dual_axis_style(ax, ax2, theme=resolved_theme, venue=venue, title=title, legend=legend)
        notes.append("dual_axis uses bars for the primary metric and a line on a secondary y-axis.")
        return FigureBundle(fig=fig, ax=(ax, ax2), theme=resolved_theme, venue=venue, notes=notes)
    elif kind_key == "table_bar":
        _require_y(y, kind_key)
        _plot_table_bar(
            ax,
            data,
            x,
            y,
            x_values,
            y_values,
            table_columns,
            resolved_theme,
            highlight_label=highlight_label,
            highlight_alpha=highlight_alpha,
            muted_alpha=muted_alpha,
        )
        legend = bool(legend and len(dict.fromkeys(y_values)) > 1)
        notes.append("table_bar uses a horizontal zero baseline and explicit table values.")
    elif kind_key == "hist":
        _plot_hist(ax, x_values, color=resolved_theme.categorical[0], bins=bins)
        legend = False
        notes.append("histogram bins are explicit; inspect bin count before interpreting distribution shape.")
    elif kind_key in {"raincloud", "rain_cloud", "distribution_box", "dist_box", "cloud_box"}:
        _require_y(y, kind_key)
        distribution_groups = list(dict.fromkeys(x_values))
        _plot_raincloud(
            ax,
            x_values,
            y_values,
            resolved_theme,
            highlight_label=highlight_label,
            highlight_alpha=highlight_alpha,
            muted_alpha=muted_alpha,
            show_points=show_points,
            point_size=point_size,
            point_alpha=point_alpha,
            max_points=max_points,
        )
        legend = bool(legend and len(distribution_groups) > 1)
        ax.set_xlabel(xlabel if xlabel is not None else _label_from_key(y))
        ax.set_ylabel(ylabel if ylabel is not None else _label_from_key(x))
        apply_camera_ready_style(ax, theme=resolved_theme, venue=venue, title=title, legend=legend)
        notes.append("raincloud plots each category as a density cloud with an IQR box and raw observations underneath.")
        return FigureBundle(fig=fig, ax=ax, theme=resolved_theme, venue=venue, notes=notes)
    elif kind_key in {"box", "violin"}:
        _require_y(y, kind_key)
        distribution_groups = list(dict.fromkeys(x_values))
        _plot_distribution(
            ax,
            kind_key,
            x_values,
            y_values,
            resolved_theme,
            highlight_label=highlight_label,
            highlight_alpha=highlight_alpha,
            muted_alpha=muted_alpha,
            show_points=show_points,
        )
        legend = bool(legend and len(distribution_groups) > 1)
        if show_points:
            notes.append("distribution charts overlay raw observations by default to avoid hiding small-sample structure.")
    elif kind_key == "heatmap":
        _require_y(y, kind_key)
        _require_z(z, kind_key)
        _plot_heatmap(
            ax,
            x_values,
            y_values,
            z_values,
            resolved_theme,
            value_labels=value_labels,
            colorbar_label=_label_from_key(z) or "Value",
        )
        legend = False
    elif kind_key in {"vector", "vector_field", "quiver", "stream", "streamplot"}:
        _require_y(y, kind_key)
        _require_u(u, kind_key)
        _require_v(v, kind_key)
        _plot_vector_field(
            ax,
            x_values,
            y_values,
            u_values,
            v_values,
            z_values,
            resolved_theme,
            metric=vector_metric,
            streamlines=streamlines or kind_key in {"stream", "streamplot"},
            normalize=normalize_vectors,
            max_points=max_points,
            colorbar_label=_label_from_key(z) if z is not None else None,
        )
        legend = False
        notes.append("vector_field draws u/v components with optional magnitude, divergence, curl, energy, direction, or explicit z coloring.")
    elif kind_key in {"corr", "correlation"}:
        _plot_correlation(ax, data, x, resolved_theme, value_labels=value_labels)
        legend = False
        notes.append("correlation uses Pearson correlation on complete finite numeric columns.")
    elif kind_key == "stacked_bar":
        _require_y(y, kind_key)
        _require_hue(hue, kind_key)
        _plot_stacked_bars(
            ax,
            x_values,
            y_values,
            hue_values,
            resolved_theme.categorical,
            value_labels=value_labels,
            annotation_bar=annotation_bar,
            highlight_label=highlight_label,
            highlight_alpha=highlight_alpha,
            muted_alpha=muted_alpha,
        )
        notes.append("stacked_bar uses separate positive and negative baselines to avoid signed-value distortion.")
    elif kind_key == "waterfall":
        _require_y(y, kind_key)
        _plot_waterfall(
            ax,
            x_values,
            y_values,
            resolved_theme,
            value_labels=bar_annotations,
            reference=reference,
            reference_label=reference_label,
            reference_style=reference_style,
        )
        notes.append("waterfall bars show additive deltas from a zero baseline.")
    elif hue_values is None:
        if kind_key not in {"barh", "lollipop"} and not pca_mode:
            _require_y(y, kind_key)
        single_label = _label_from_key(y) if confidence_requested and y is not None else None
        _plot_one(
            ax,
            kind_key,
            x_values,
            y_values,
            color=resolved_theme.categorical[0],
            label=single_label,
            error_values=error_values,
            ci_values=ci_values,
            ci_low_values=ci_low_values,
            ci_high_values=ci_high_values,
            ci_alpha=ci_alpha_value,
            ci_label=ci_label,
            bar_decoration=bar_decoration,
            bar_style=bar_style,
            hatch=hatch,
            value_labels=bar_annotations,
            reference=reference,
            reference_label=reference_label,
            reference_style=reference_style,
            zero_baseline=_uses_zero_baseline(kind_key, zero_baseline),
            alpha=highlight_alpha,
        )
    elif kind_key == "bar":
        _require_y(y, kind_key)
        _plot_grouped_bars(
            ax,
            x_values,
            y_values,
            hue_values,
            resolved_theme.categorical,
            bar_decoration=bar_decoration,
            bar_style=bar_style,
            hatch=hatch,
            value_labels=bar_annotations,
            reference=reference,
            reference_label=reference_label,
            reference_style=reference_style,
            zero_baseline=_uses_zero_baseline(kind_key, zero_baseline),
            highlight_label=highlight_label,
            highlight_alpha=highlight_alpha,
            muted_alpha=muted_alpha,
        )
    else:
        if not pca_mode:
            _require_y(y, kind_key)
        direct_label_supported = kind_key in {"line", "step", "area", "scatter", "errorbar"}
        extras = {"error_y": error_values, "ci": ci_values, "ci_low": ci_low_values, "ci_high": ci_high_values}
        for index, (label, group_x, group_y, group_extras) in enumerate(_group_xy_with_extras(x_values, y_values, hue_values, extras)):
            alpha = _alpha_for_label(label, highlight_label, highlight_alpha, muted_alpha)
            color = resolved_theme.categorical[index % len(resolved_theme.categorical)]
            plotted_x = _plot_one(
                ax,
                kind_key,
                group_x,
                group_y,
                label=str(label),
                color=color,
                error_values=group_extras.get("error_y"),
                ci_values=group_extras.get("ci"),
                ci_low_values=group_extras.get("ci_low"),
                ci_high_values=group_extras.get("ci_high"),
                ci_alpha=ci_alpha_value,
                ci_label=ci_label,
                bar_decoration=bar_decoration,
                bar_style=bar_style,
                hatch=hatch,
                value_labels=bar_annotations,
                reference=reference,
                reference_label=reference_label,
                reference_style=reference_style,
                zero_baseline=_uses_zero_baseline(kind_key, zero_baseline),
                alpha=alpha,
            )
            if direct_label and direct_label_supported:
                _direct_label_series(ax, plotted_x, group_y, str(label), color, alpha, resolved_theme)

    if pca_info is not None:
        ax._tarchic_pca = pca_info
        ax.set_xlabel(xlabel if xlabel is not None else _pca_axis_label(pca_info, 0))
        ax.set_ylabel(ylabel if ylabel is not None else _pca_axis_label(pca_info, 1))
        notes.append(_pca_note(pca_info, display_components=2))
    elif xlabel is not None or x is not None:
        ax.set_xlabel(xlabel if xlabel is not None else _label_from_key(x))
        if ylabel is not None:
            ax.set_ylabel(ylabel)
        elif y is not None:
            ax.set_ylabel(_label_from_key(y))
    else:
        if ylabel is not None:
            ax.set_ylabel(ylabel)
        elif y is not None:
            ax.set_ylabel(_label_from_key(y))
    apply_camera_ready_style(ax, theme=resolved_theme, venue=venue, title=title, legend=legend)
    if kind_key in {"heatmap", "corr", "correlation"}:
        _style_matrix_axes(ax, resolved_theme)
    return FigureBundle(fig=fig, ax=ax, theme=resolved_theme, venue=venue, notes=notes)


def pair_diagnostics(
    data: Any,
    *,
    columns: list[Any] | tuple[Any, ...],
    hue: Any | None = None,
    venue: str = "neurips26",
    width: str = "full",
    aspect: float = 0.78,
    theme: str | Theme | dict[str, Any] | None = None,
    bins: int = 18,
) -> FigureBundle:
    """Draw a pair-plot diagnostic matrix with KDE-like diagonals."""
    if len(columns) < 2:
        raise ValueError("pair_diagnostics requires at least two columns.")

    resolved_theme = load_theme(theme)
    column_values = [_column(data, column, role=f"columns[{column!r}]") for column in columns]
    hue_raw = _column(data, hue, role="hue") if hue is not None else None
    _validate_lengths(
        "pair_diagnostics",
        {str(column): values for column, values in zip(columns, column_values)} | {"hue": hue_raw},
    )
    values = np.column_stack([_numeric_array(values, str(column)) for column, values in zip(columns, column_values)])
    finite_rows = np.all(np.isfinite(values), axis=1)
    if finite_rows.sum() < 2:
        raise ValueError("pair_diagnostics requires at least two complete finite rows.")
    values = values[finite_rows]
    hue_values = np.asarray(hue_raw, dtype=object)[finite_rows] if hue_raw is not None else None

    size = figure_size(venue, width=width, aspect=aspect)
    fig, axes = plt.subplots(len(columns), len(columns), figsize=size, squeeze=False)
    fig.patch.set_facecolor(resolved_theme.background)
    groups = list(dict.fromkeys(hue_values)) if hue_values is not None else [None]

    for row_index, row_name in enumerate(columns):
        for column_index, column_name in enumerate(columns):
            ax = axes[row_index, column_index]
            _apply_panel_axis_style(ax, resolved_theme)
            if row_index == column_index:
                for group_index, group in enumerate(groups):
                    mask = np.ones(len(values), dtype=bool) if group is None else hue_values == group
                    series = values[mask, column_index]
                    color = resolved_theme.categorical[group_index % len(resolved_theme.categorical)]
                    ax.hist(series, bins=bins, density=True, color=color, alpha=0.16, edgecolor=resolved_theme.background)
                    xs, density = _density_curve(series)
                    ax.plot(xs, density, color=color, linewidth=1.15)
                mu = float(np.mean(values[:, column_index]))
                sigma = float(np.std(values[:, column_index]))
                ax.text(
                    0.96,
                    0.92,
                    f"mu={mu:.2f}\nsd={sigma:.2f}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=max(6.2, resolved_theme.tick_label_size_pt - 2.0),
                    color=resolved_theme.foreground,
                )
            else:
                for group_index, group in enumerate(groups):
                    mask = np.ones(len(values), dtype=bool) if group is None else hue_values == group
                    color = resolved_theme.categorical[group_index % len(resolved_theme.categorical)]
                    ax.scatter(
                        values[mask, column_index],
                        values[mask, row_index],
                        s=13,
                        color=color,
                        alpha=0.72,
                        edgecolor=resolved_theme.background,
                        linewidth=0.28,
                    )

            if row_index == len(columns) - 1:
                ax.set_xlabel(column_name)
            else:
                ax.set_xticklabels([])
            if column_index == 0:
                ax.set_ylabel(row_name)
            else:
                ax.set_yticklabels([])

    legend_artist = _add_figure_legend(fig, groups, resolved_theme) if hue_values is not None else None
    _apply_figure_grid_layout(
        fig,
        axes,
        legend_artist,
        left=0.11,
        right=0.985,
        top=0.965,
        bottom=0.17 if hue_values is not None else 0.11,
        wspace=0.12,
        hspace=0.12,
    )
    notes = ["pair_diagnostics uses complete finite rows and shows marginal density plus pairwise scatter."]
    return FigureBundle(fig=fig, ax=axes, theme=resolved_theme, venue=venue, notes=notes)


def trajectory_grid(
    data: Any,
    *,
    row: Any,
    step: Any,
    x: Any,
    y: Any,
    hue: Any | None = None,
    context: Any | None = None,
    context_x: Any | None = None,
    context_y: Any | None = None,
    venue: str = "neurips26",
    width: str = "full",
    aspect: float = 0.72,
    theme: str | Theme | dict[str, Any] | None = None,
    point_size: float = 26.0,
    context_size: float = 13.0,
) -> FigureBundle:
    """Draw a row-by-stage process grid with pale context and colored focus points."""
    resolved_theme = load_theme(theme)
    row_values = _column(data, row, role="row")
    step_values = _column(data, step, role="step")
    x_raw = _column(data, x, role="x")
    y_raw = _column(data, y, role="y")
    hue_values = _column(data, hue, role="hue") if hue is not None else ["series"] * len(x_raw)
    _validate_lengths(
        "trajectory_grid",
        {"row": row_values, "step": step_values, "x": x_raw, "y": y_raw, "hue": hue_values},
    )
    x_values = _numeric_array(x_raw, _label_from_key(x) or "x")
    y_values = _numeric_array(y_raw, _label_from_key(y) or "y")

    rows = list(dict.fromkeys(row_values))
    steps = list(dict.fromkeys(step_values))
    size = figure_size(venue, width=width, aspect=aspect)
    fig, axes = plt.subplots(len(rows), len(steps), figsize=size, squeeze=False)
    fig.patch.set_facecolor(resolved_theme.background)
    groups = list(dict.fromkeys(hue_values))

    context_payload = _context_columns(context, context_x or x, context_y or y, row, step) if context is not None else None

    for row_index, row_label in enumerate(rows):
        for step_index, step_label in enumerate(steps):
            ax = axes[row_index, step_index]
            _apply_scene_axis_style(ax, resolved_theme)
            if context_payload is not None:
                ctx_x, ctx_y = _filter_context(context_payload, row_label, step_label)
                ax.scatter(ctx_x, ctx_y, s=context_size, color="#b8bec7", alpha=0.25, linewidth=0.0, zorder=1)

            panel_mask = np.array([rv == row_label and sv == step_label for rv, sv in zip(row_values, step_values)])
            for group_index, group in enumerate(groups):
                mask = panel_mask & np.array([hv == group for hv in hue_values])
                if not np.any(mask):
                    continue
                color = resolved_theme.categorical[group_index % len(resolved_theme.categorical)]
                ax.plot(x_values[mask], y_values[mask], color=color, alpha=0.78, linewidth=1.0, zorder=2)
                ax.scatter(
                    x_values[mask],
                    y_values[mask],
                    s=point_size,
                    color=color,
                    alpha=0.94,
                    edgecolor=resolved_theme.background,
                    linewidth=0.45,
                    zorder=3,
                )
            if row_index == 0:
                ax.set_title(str(step_label), fontsize=resolved_theme.legend_size_pt, color=resolved_theme.foreground, pad=4)
            if step_index == 0:
                ax.text(
                    -0.08,
                    0.5,
                    str(row_label),
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=resolved_theme.legend_size_pt,
                    color=resolved_theme.foreground,
                    fontweight="semibold",
                )

    _set_shared_scene_limits(axes, x_values, y_values, context_payload)
    legend_artist = _add_figure_legend(fig, groups, resolved_theme) if hue is not None else None
    _apply_figure_grid_layout(
        fig,
        axes,
        legend_artist,
        left=0.12,
        right=0.985,
        top=0.93,
        bottom=0.15,
        wspace=0.08,
        hspace=0.14,
    )
    notes = ["trajectory_grid keeps context pale and uses persistent colors for the changing focus object."]
    return FigureBundle(fig=fig, ax=axes, theme=resolved_theme, venue=venue, notes=notes)


def vector_field_grid(
    data: Any,
    *,
    tile: Any,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    z: Any | None = None,
    venue: str = "neurips26",
    width: str = "full",
    aspect: float = 0.72,
    theme: str | Theme | dict[str, Any] | None = None,
    columns: int = 3,
    vector_metric: str | None = None,
    streamlines: bool = False,
    normalize_vectors: bool = False,
    max_points: int | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> FigureBundle:
    """Draw vector fields as equal-sized square tiles with shared limits."""
    resolved_theme = load_theme(theme)
    tile_values = _column(data, tile, role="tile")
    x_values = _column(data, x, role="x")
    y_values = _column(data, y, role="y")
    u_values = _column(data, u, role="u")
    v_values = _column(data, v, role="v")
    z_values = _column(data, z, role="z") if z is not None else None
    _validate_lengths(
        "vector_field_grid",
        {"tile": tile_values, "x": x_values, "y": y_values, "u": u_values, "v": v_values, "z": z_values},
    )
    column_count = _validate_grid_columns(columns)
    tiles = list(dict.fromkeys(tile_values))
    if not tiles:
        raise ValueError("vector_field_grid requires at least one tile.")
    row_count = int(np.ceil(len(tiles) / column_count))
    payloads: list[dict[str, Any]] = []
    scalars: list[np.ndarray] = []
    scalar_label = ""
    signed = False
    for tile_label in tiles:
        payload = _vector_tile_payload(
            tile_label,
            tile_values,
            x_values,
            y_values,
            u_values,
            v_values,
            z_values,
        )
        scalar, label, tile_signed = _vector_scalar_values(
            payload["x"],
            payload["y"],
            payload["u"],
            payload["v"],
            payload["z"],
            vector_metric,
            colorbar_label=_label_from_key(z) if z is not None else None,
        )
        payloads.append(payload)
        if scalar is not None:
            scalars.append(scalar)
            scalar_label = scalar_label or label
            signed = signed or tile_signed

    size = figure_size(venue, width=width, aspect=aspect)
    fig = plt.figure(figsize=size)
    fig.patch.set_facecolor(resolved_theme.background)
    axes, colorbar_box = _equal_tile_axes(fig, row_count, column_count, reserve_colorbar=bool(scalars))
    scalar_limits = _combined_scalar_limits(scalars) if scalars else None
    mappable = None
    for index, (tile_label, payload) in enumerate(zip(tiles, payloads)):
        ax = axes.flat[index]
        _apply_panel_axis_style(ax, resolved_theme)
        ax.set_box_aspect(1)
        mappable, scalar_label, signed = _plot_vector_field(
            ax,
            payload["x"].tolist(),
            payload["y"].tolist(),
            payload["u"].tolist(),
            payload["v"].tolist(),
            payload["z"].tolist() if payload["z"] is not None else None,
            resolved_theme,
            metric=vector_metric,
            streamlines=streamlines,
            normalize=normalize_vectors,
            max_points=max_points,
            colorbar_label=_label_from_key(z) if z is not None else None,
            colorbar=False,
            scalar_limits=scalar_limits,
        )
        ax.set_title(str(tile_label), fontsize=resolved_theme.legend_size_pt, color=resolved_theme.foreground, pad=4, fontfamily=resolved_theme.font_family)
        if index // column_count == row_count - 1:
            ax.set_xlabel(xlabel if xlabel is not None else _label_from_key(x))
        else:
            ax.set_xticklabels([])
        if index % column_count == 0:
            ax.set_ylabel(ylabel if ylabel is not None else _label_from_key(y))
        else:
            ax.set_yticklabels([])

    for ax in axes.flat[len(tiles) :]:
        ax.set_visible(False)

    _set_shared_vector_limits(axes, payloads)
    if mappable is not None:
        colorbar_ax = fig.add_axes(colorbar_box)
        colorbar = fig.colorbar(mappable, cax=colorbar_ax)
        _style_colorbar(colorbar, resolved_theme, label=scalar_label)
        _set_shared_vector_limits(axes, payloads)
    notes = ["vector_field_grid renders each vector field in an equal-sized square tile with shared x/y limits."]
    return FigureBundle(fig=fig, ax=axes, theme=resolved_theme, venue=venue, notes=notes)


def save(fig, path: str | Path, *, dpi: int = 600) -> Path:
    output = Path(path)
    if output.suffix == "":
        output = output.with_suffix(".pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", format=output.suffix.lstrip("."))
    return output


def _plot_pareto(
    ax,
    x_values: list[Any],
    y_values: list[Any],
    theme: Theme,
    *,
    bar_label: str,
    line_label: str,
    value_labels: bool,
    reference: float | None,
    reference_label: str | bool | None,
    reference_style: Mapping[str, Any] | None,
    sort: bool,
):
    values = _numeric_array(y_values, "y")
    if np.any(values < 0):
        raise ValueError("kind='pareto' requires non-negative y values.")
    total = float(values.sum())
    if total <= 0:
        raise ValueError("kind='pareto' requires y values with positive total.")

    labels = [str(value) for value in x_values]
    order = np.argsort(values)[::-1] if sort else np.arange(len(values))
    sorted_values = values[order]
    sorted_labels = [labels[index] for index in order]
    positions = np.arange(len(sorted_values), dtype=float)

    bars = ax.bar(positions, sorted_values, color=theme.categorical[0], width=0.72, label=bar_label, alpha=0.92)
    _decorate_bars(ax, bars, None, color=theme.categorical[0], value_labels=value_labels)
    ax.set_xticks(positions)
    ax.set_xticklabels(sorted_labels)
    _enforce_zero_baseline(ax)

    cumulative = np.cumsum(sorted_values) / total * 100.0
    ax2 = ax.twinx()
    ax2.plot(
        positions,
        cumulative,
        color=theme.categorical[1],
        marker="o",
        markersize=theme.marker_size_pt,
        linewidth=theme.line_width_pt,
        label=line_label,
    )
    ax2.set_ylim(0, 105)
    ax2.set_yticks([0, 25, 50, 75, 100])
    if reference is not None:
        _add_reference_line(
            ax2,
            reference,
            label=reference_label,
            style=reference_style,
            default_label=f"Reference = {reference:g}%",
        )
    return ax2


def _plot_dual_axis(
    ax,
    x_values: list[Any],
    y_values: list[Any],
    y2_values: list[Any],
    theme: Theme,
    *,
    bar_label: str,
    line_label: str,
    bar_decoration: str | list[str] | tuple[str, ...] | None,
    bar_style: Any | None,
    hatch: bool | str | list[str] | tuple[str, ...] | dict[Any, str] | None,
    value_labels: bool,
    reference: float | None,
    reference_label: str | bool | None,
    reference_style: Mapping[str, Any] | None,
    zero_baseline: bool,
):
    primary = _numeric_array(y_values, "y")
    secondary = _numeric_array(y2_values, "y2")
    if len(primary) != len(secondary) or len(primary) != len(x_values):
        raise ValueError("kind='dual_axis' requires x, y, and y2 with the same length.")

    labels = [str(value) for value in x_values]
    positions = np.arange(len(labels), dtype=float)
    bars = ax.bar(positions, primary, color=theme.categorical[0], width=0.68, label=bar_label, alpha=0.88)
    _decorate_bars(
        ax,
        bars,
        bar_decoration,
        color=theme.categorical[0],
        value_labels=value_labels,
        bar_style=bar_style,
        contexts=_bar_contexts(labels, primary.tolist()),
        hatches=_resolve_hatches(hatch, len(bars), labels=labels),
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    if zero_baseline:
        _enforce_zero_baseline(ax)

    ax2 = ax.twinx()
    ax2.plot(
        positions,
        secondary,
        color=theme.categorical[1],
        marker="o",
        markersize=theme.marker_size_pt,
        linewidth=theme.line_width_pt,
        label=line_label,
    )
    if reference is not None:
        _add_reference_line(ax, reference, label=reference_label, style=reference_style)
    return ax2


def _apply_panel_axis_style(ax, theme: Theme) -> None:
    ax.set_facecolor(theme.background)
    ax.set_axisbelow(True)
    ax.grid(True, color=theme.grid_color, alpha=theme.grid_alpha, linewidth=theme.grid_linewidth_pt, linestyle=(0, (4.0, 4.0)))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.foreground)
        ax.spines[side].set_linewidth(theme.spine_linewidth_pt)
        ax.spines[side].set_position(("outward", theme.spine_offset_pt))
    ax.tick_params(axis="both", colors=theme.foreground, labelsize=max(6.4, theme.tick_label_size_pt - 1.4), width=theme.spine_linewidth_pt, length=2.2)
    ax.xaxis.label.set_size(max(7.0, theme.axis_label_size_pt - 2.0))
    ax.yaxis.label.set_size(max(7.0, theme.axis_label_size_pt - 2.0))
    ax.xaxis.label.set_color(theme.foreground)
    ax.yaxis.label.set_color(theme.foreground)
    ax.xaxis.label.set_fontfamily(theme.font_family)
    ax.yaxis.label.set_fontfamily(theme.font_family)


def _apply_scene_axis_style(ax, theme: Theme) -> None:
    ax.set_facecolor(theme.background)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _density_curve(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    series = np.asarray(values, dtype=float)
    if series.size == 0:
        return np.array([]), np.array([])
    data_min = float(np.min(series))
    data_max = float(np.max(series))
    spread = max(data_max - data_min, float(np.std(series)), 1e-6)
    xs = np.linspace(data_min - 0.08 * spread, data_max + 0.08 * spread, 160)
    if series.size == 1 or np.std(series) == 0:
        bandwidth = spread / 12.0
    else:
        bandwidth = max(1.06 * float(np.std(series)) * series.size ** (-1 / 5), spread / 80.0)
    scaled = (xs[:, None] - series[None, :]) / bandwidth
    density = np.exp(-0.5 * scaled**2).sum(axis=1) / (series.size * bandwidth * np.sqrt(2.0 * np.pi))
    return xs, density


def _add_figure_legend(fig, groups: list[Any], theme: Theme):
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=theme.categorical[index % len(theme.categorical)],
            label=str(group),
            markersize=4.2,
            linewidth=1.15,
        )
        for index, group in enumerate(groups)
    ]
    return _add_figure_legend_handles(fig, handles, [str(group) for group in groups], theme)


def _add_figure_legend_handles(fig, handles, labels: list[str] | tuple[str, ...], theme: Theme):
    labels = [str(label) for label in labels]
    legend = fig.legend(
        handles=handles,
        labels=labels,
        loc="lower left",
        bbox_to_anchor=(0.10, 0.025, 0.80, 0.0),
        bbox_transform=fig.transFigure,
        ncol=min(len(labels), _MAX_FIGURE_LEGEND_COLUMNS),
        mode="expand",
        frameon=True,
        fancybox=False,
        fontsize=theme.legend_size_pt,
        columnspacing=1.2,
        handlelength=1.5,
        borderaxespad=0.0,
        borderpad=0.38,
        framealpha=0.96,
    )
    frame = legend.get_frame()
    frame.set_facecolor(theme.background)
    frame.set_edgecolor(theme.grid_color)
    frame.set_linewidth(0.55)
    for text in legend.get_texts():
        text.set_color(theme.foreground)
        text.set_fontfamily(theme.font_family)
    legend._tarchic_handles = tuple(handles)
    legend._tarchic_labels = tuple(labels)
    legend._tarchic_theme = theme
    return legend


def _apply_figure_grid_layout(
    fig,
    axes: np.ndarray,
    legend,
    *,
    left: float,
    right: float,
    top: float,
    bottom: float,
    wspace: float,
    hspace: float,
    legend_gap_pt: float = _FIGURE_LEGEND_X_AXIS_GAP_PT,
) -> None:
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=wspace, hspace=hspace)
    if legend is not None:
        legend = _separate_figure_legend_from_axes(fig, axes, legend, legend_gap_pt=legend_gap_pt)
    _reserve_figure_visible_margins(fig, axes, legend)


def _separate_figure_legend_from_axes(fig, axes: np.ndarray, legend, *, legend_gap_pt: float):
    for _ in range(10):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        axes_list = _visible_axes(axes)
        if not axes_list:
            return legend

        axes_window = _bbox_union([axis.get_window_extent(renderer) for axis in axes_list])
        legend, changed = _fit_figure_legend_to_grid(fig, legend, axes_window.width, renderer)
        if changed:
            continue

        content_boxes = [box for axis in axes_list for box in _axis_content_bboxes(axis, renderer)]
        if not content_boxes:
            return legend
        content_bottom = min(box.y0 for box in content_boxes)

        fig_width_px = fig.get_size_inches()[0] * fig.dpi
        fig_height_px = fig.get_size_inches()[1] * fig.dpi
        legend_bbox = legend.get_window_extent(renderer)
        gap_px = _points_to_pixels(renderer, legend_gap_pt, fig.dpi)
        desired_legend_y0 = content_bottom - gap_px - legend_bbox.height
        legend_y0 = max(_FIGURE_EDGE_PAD_PX, desired_legend_y0)
        legend.set_bbox_to_anchor(
            (
                axes_window.x0 / fig_width_px,
                legend_y0 / fig_height_px,
                axes_window.width / fig_width_px,
                0.0,
            ),
            transform=fig.transFigure,
        )
        if desired_legend_y0 >= _FIGURE_EDGE_PAD_PX:
            return legend

        needed_px = _FIGURE_EDGE_PAD_PX - desired_legend_y0
        subplot = fig.subplotpars
        fig.subplots_adjust(bottom=min(_MAX_FIGURE_LEGEND_BOTTOM, subplot.bottom + needed_px / fig_height_px + 0.012))
    return legend


def _fit_figure_legend_to_grid(fig, legend, available_width_px: float, renderer):
    ncols = _figure_legend_grid_columns(legend, available_width_px, renderer)
    if ncols == getattr(legend, "_ncols", ncols):
        return legend, False
    handles = legend._tarchic_handles
    labels = legend._tarchic_labels
    theme = legend._tarchic_theme
    legend.remove()
    legend = fig.legend(
        handles=handles,
        labels=labels,
        loc="lower left",
        bbox_to_anchor=(0.10, 0.025, 0.80, 0.0),
        bbox_transform=fig.transFigure,
        ncol=ncols,
        mode="expand",
        frameon=True,
        fancybox=False,
        fontsize=theme.legend_size_pt,
        columnspacing=1.2,
        handlelength=1.5,
        borderaxespad=0.0,
        borderpad=0.38,
        framealpha=0.96,
    )
    legend._tarchic_handles = tuple(handles)
    legend._tarchic_labels = tuple(labels)
    legend._tarchic_theme = theme
    frame = legend.get_frame()
    frame.set_facecolor(theme.background)
    frame.set_edgecolor(theme.grid_color)
    frame.set_linewidth(0.55)
    for text in legend.get_texts():
        text.set_color(theme.foreground)
        text.set_fontfamily(theme.font_family)
    return legend, True


def _figure_legend_grid_columns(legend, available_width_px: float, renderer) -> int:
    texts = legend.get_texts()
    if not texts:
        return 1

    max_columns = min(len(texts), _MAX_FIGURE_LEGEND_COLUMNS)
    font_px = _legend_font_px(legend, renderer)
    entry_widths = [
        text.get_window_extent(renderer).width
        + legend.handlelength * font_px
        + legend.handletextpad * font_px
        for text in texts
    ]
    max_entry_width = max(entry_widths)
    border_px = 2.0 * legend.borderpad * font_px
    for ncols in range(max_columns, 0, -1):
        spacing_px = max(0, ncols - 1) * legend.columnspacing * font_px
        cell_width = (available_width_px - border_px - spacing_px) / ncols
        if max_entry_width <= cell_width:
            return ncols
    return 1


def _reserve_figure_visible_margins(fig, axes: np.ndarray, legend) -> None:
    for _ in range(5):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_width_px, fig_height_px = fig.get_size_inches() * fig.dpi
        boxes = [box for axis in _visible_axes(axes) for box in _axis_content_bboxes(axis, renderer)]
        if legend is not None:
            boxes.append(legend.get_window_extent(renderer))
        if not boxes:
            return
        left_edge = min(box.x0 for box in boxes)
        bottom_edge = min(box.y0 for box in boxes)
        subplot = fig.subplotpars
        adjusted = False
        if left_edge < _FIGURE_EDGE_PAD_PX:
            fig.subplots_adjust(left=min(0.42, subplot.left + (_FIGURE_EDGE_PAD_PX - left_edge) / fig_width_px))
            adjusted = True
        if bottom_edge < _FIGURE_EDGE_PAD_PX:
            fig.subplots_adjust(bottom=min(_MAX_FIGURE_LEGEND_BOTTOM, subplot.bottom + (_FIGURE_EDGE_PAD_PX - bottom_edge) / fig_height_px))
            adjusted = True
        if not adjusted:
            return


def _visible_axes(axes: np.ndarray) -> list[Any]:
    return [axis for axis in np.asarray(axes, dtype=object).flat if axis.get_visible()]


def _axis_content_bboxes(axis, renderer) -> list[Any]:
    boxes = []
    tight_bbox = axis.get_tightbbox(renderer)
    if tight_bbox is not None:
        boxes.append(tight_bbox)
    if getattr(axis, "name", None) == "3d":
        for projected_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
            bbox = projected_axis.get_tightbbox(renderer)
            if bbox is not None:
                boxes.append(bbox)
    return boxes


def _bbox_union(boxes):
    boxes = list(boxes)
    x0 = min(box.x0 for box in boxes)
    y0 = min(box.y0 for box in boxes)
    x1 = max(box.x1 for box in boxes)
    y1 = max(box.y1 for box in boxes)
    return Bbox.from_extents(x0, y0, x1, y1)


def _legend_font_px(legend, renderer) -> float:
    texts = legend.get_texts()
    font_size_pt = texts[0].get_fontsize() if texts else 9.0
    return _points_to_pixels(renderer, font_size_pt, legend.figure.dpi)


def _points_to_pixels(renderer, points: float, dpi: float) -> float:
    try:
        return renderer.points_to_pixels(points)
    except AttributeError:
        return points * dpi / 72.0


def _context_columns(context: Any, x_key: Any, y_key: Any, row_key: Any, step_key: Any) -> dict[str, Any]:
    x_values = _column(context, x_key, role="context_x")
    y_values = _column(context, y_key, role="context_y")
    row_values = _column(context, row_key, role="context_row") if _has_column(context, row_key) else None
    step_values = _column(context, step_key, role="context_step") if _has_column(context, step_key) else None
    _validate_lengths(
        "trajectory_grid context",
        {"context_x": x_values, "context_y": y_values, "context_row": row_values, "context_step": step_values},
    )
    return {
        "x": _numeric_array(x_values, _label_from_key(x_key) or "context_x"),
        "y": _numeric_array(y_values, _label_from_key(y_key) or "context_y"),
        "row": row_values,
        "step": step_values,
    }


def _filter_context(payload: dict[str, Any], row_label: Any, step_label: Any) -> tuple[np.ndarray, np.ndarray]:
    mask = np.ones(len(payload["x"]), dtype=bool)
    if payload["row"] is not None:
        mask &= np.array([value == row_label for value in payload["row"]])
    if payload["step"] is not None:
        mask &= np.array([value == step_label for value in payload["step"]])
    return payload["x"][mask], payload["y"][mask]


def _set_shared_scene_limits(axes: np.ndarray, x_values: np.ndarray, y_values: np.ndarray, context_payload: dict[str, Any] | None) -> None:
    all_x = x_values if context_payload is None else np.concatenate([x_values, context_payload["x"]])
    all_y = y_values if context_payload is None else np.concatenate([y_values, context_payload["y"]])
    x_span = max(float(np.max(all_x) - np.min(all_x)), 1e-6)
    y_span = max(float(np.max(all_y) - np.min(all_y)), 1e-6)
    x_pad = x_span * 0.08
    y_pad = y_span * 0.08
    for ax in axes.flat:
        ax.set_xlim(float(np.min(all_x)) - x_pad, float(np.max(all_x)) + x_pad)
        ax.set_ylim(float(np.min(all_y)) - y_pad, float(np.max(all_y)) + y_pad)


def _validate_confidence_request(
    kind: str,
    *,
    ci_values: list[Any] | None,
    ci_low_values: list[Any] | None,
    ci_high_values: list[Any] | None,
) -> None:
    if kind not in {"line", "step"}:
        raise ValueError("ci, ci_low, and ci_high are only supported for kind='line' or kind='step'.")
    if ci_values is not None and (ci_low_values is not None or ci_high_values is not None):
        raise ValueError("Pass either ci for symmetric confidence intervals or ci_low and ci_high for explicit bounds, not both.")
    if (ci_low_values is None) != (ci_high_values is None):
        raise ValueError("ci_low and ci_high must be provided together.")


def _validate_ci_alpha(ci_alpha: float) -> float:
    try:
        value = float(ci_alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("ci_alpha must be a finite number between 0 and 1.") from exc
    if not np.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("ci_alpha must be a finite number between 0 and 1.")
    return value


def _validate_point_size(point_size: float | None, *, default: float) -> float:
    if point_size is None:
        return default
    try:
        value = float(point_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("point_size must be a positive finite number.") from exc
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("point_size must be a positive finite number.")
    return value


def _validate_point_alpha(point_alpha: float | None, *, default: float) -> float:
    if point_alpha is None:
        return default
    try:
        value = float(point_alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("point_alpha must be a finite number between 0 and 1.") from exc
    if not np.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("point_alpha must be a finite number between 0 and 1.")
    return value


def _validate_max_points(max_points: int | None) -> int | None:
    if max_points is None:
        return None
    if isinstance(max_points, bool):
        raise ValueError("max_points must be a positive integer.")
    try:
        value = int(max_points)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_points must be a positive integer.") from exc
    if value <= 0 or value != max_points:
        raise ValueError("max_points must be a positive integer.")
    return value


def _confidence_bounds(
    y_values: list[Any],
    *,
    ci_values: list[Any] | None,
    ci_low_values: list[Any] | None,
    ci_high_values: list[Any] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    if ci_values is None and ci_low_values is None and ci_high_values is None:
        return None
    y_numeric = _numeric_array(y_values, "y")
    if ci_values is not None:
        widths = _numeric_array(ci_values, "ci")
        _validate_interval_vector_length("ci", widths, len(y_numeric))
        if np.any(widths < 0):
            raise ValueError("ci values must be non-negative.")
        return y_numeric - widths, y_numeric + widths
    if ci_low_values is None or ci_high_values is None:
        raise ValueError("ci_low and ci_high must be provided together.")
    lower = _numeric_array(ci_low_values, "ci_low")
    upper = _numeric_array(ci_high_values, "ci_high")
    _validate_interval_vector_length("ci_low", lower, len(y_numeric))
    _validate_interval_vector_length("ci_high", upper, len(y_numeric))
    if np.any(lower > upper):
        raise ValueError("ci_low must be less than or equal to ci_high for every point.")
    return lower, upper


def _validate_interval_vector_length(name: str, values: np.ndarray, expected: int) -> None:
    if values.ndim != 1:
        raise ValueError(f"{name} must resolve to a 1D sequence.")
    if len(values) != expected:
        raise ValueError(f"{name} length must match y length; got {len(values)} and {expected}.")


def _line_x_values(ax, x_values: list[Any], *, force_positions: bool) -> list[Any] | np.ndarray:
    if not force_positions:
        return x_values
    if _requires_positional_x_for_band(x_values):
        positions = np.arange(len(x_values), dtype=float)
        ax.set_xticks(positions)
        ax.set_xticklabels([str(value) for value in x_values])
        return positions
    return _numeric_array(x_values, "x")


def _requires_positional_x_for_band(x_values: list[Any]) -> bool:
    for value in x_values:
        if isinstance(value, (str, bytes)):
            return True
        try:
            float(value)
        except (TypeError, ValueError):
            return True
    return False


def _plot_confidence_band(
    ax,
    x_values: list[Any] | np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    *,
    color: str,
    alpha: float,
    label: str | None,
    step: str | None = None,
) -> None:
    lower, upper = bounds
    kwargs: dict[str, Any] = {
        "color": color,
        "alpha": alpha,
        "linewidth": 0,
        "label": label if label is not None else "_nolegend_",
        "zorder": 1,
    }
    if step is not None:
        kwargs["step"] = step
    collection = ax.fill_between(x_values, lower, upper, **kwargs)
    collection._tarchic_preserve_linewidth = True


def _plot_scatter3d(
    ax,
    x_values: list[Any],
    y_values: list[Any],
    z_values: list[Any] | None,
    hue_values: list[Any] | None,
    theme: Theme,
    *,
    highlight_label: Any | None,
    highlight_alpha: float,
    muted_alpha: float,
    point_size: float | None,
    point_alpha: float | None,
    max_points: int | None,
) -> None:
    if z_values is None:
        raise ValueError("kind='scatter3d' requires z.")
    x_numeric = _numeric_array(x_values, "x")
    y_numeric = _numeric_array(y_values, "y")
    z_numeric = _numeric_array(z_values, "z")
    marker_size = _validate_point_size(point_size, default=7.0)
    marker_alpha = _validate_point_alpha(point_alpha, default=0.70)
    sample_limit = _validate_max_points(max_points)
    x_numeric, y_numeric, z_numeric, hue_values = _thin_scatter3d_points(
        x_numeric,
        y_numeric,
        z_numeric,
        hue_values,
        sample_limit,
    )
    if hue_values is None:
        ax.scatter(
            x_numeric,
            y_numeric,
            z_numeric,
            s=marker_size,
            color=theme.categorical[0],
            alpha=marker_alpha * highlight_alpha,
            edgecolor=theme.background,
            linewidth=0.12,
            depthshade=False,
        )
    else:
        groups = list(dict.fromkeys(hue_values))
        hue_array = np.asarray(hue_values, dtype=object)
        for index, group in enumerate(groups):
            mask = hue_array == group
            alpha = _alpha_for_label(group, highlight_label, highlight_alpha, muted_alpha)
            ax.scatter(
                x_numeric[mask],
                y_numeric[mask],
                z_numeric[mask],
                s=marker_size,
                color=theme.categorical[index % len(theme.categorical)],
                alpha=marker_alpha * alpha,
                edgecolor=theme.background,
                linewidth=0.12,
                depthshade=False,
                label=str(group),
            )
    _set_equal_3d_limits(ax, x_numeric, y_numeric, z_numeric)


def _thin_scatter3d_points(
    x_values: np.ndarray,
    y_values: np.ndarray,
    z_values: np.ndarray,
    hue_values: list[Any] | None,
    max_points: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Any] | None]:
    if max_points is None or len(x_values) <= max_points:
        return x_values, y_values, z_values, hue_values
    indices = _stratified_point_indices(len(x_values), max_points, hue_values)
    thinned_hue = None if hue_values is None else [hue_values[index] for index in indices]
    return x_values[indices], y_values[indices], z_values[indices], thinned_hue


def _stratified_point_indices(total: int, max_points: int, hue_values: list[Any] | None) -> np.ndarray:
    if hue_values is None:
        return np.linspace(0, total - 1, max_points, dtype=int)

    hue_array = np.asarray(hue_values, dtype=object)
    groups = list(dict.fromkeys(hue_values))
    group_indices = [np.flatnonzero(hue_array == group) for group in groups]
    selected: list[int] = []
    if max_points < len(group_indices):
        largest_groups = sorted(range(len(group_indices)), key=lambda index: (-len(group_indices[index]), index))[:max_points]
        for group_index in sorted(largest_groups):
            selected.append(int(group_indices[group_index][len(group_indices[group_index]) // 2]))
        return np.asarray(sorted(selected), dtype=int)

    raw_counts = np.asarray([len(indices) * max_points / total for indices in group_indices], dtype=float)
    counts = np.maximum(1, np.floor(raw_counts).astype(int))
    remainder = max_points - int(np.sum(counts))
    if remainder > 0:
        fractional_order = np.argsort(-(raw_counts - np.floor(raw_counts)))
        for index in fractional_order[:remainder]:
            counts[index] += 1
    elif remainder < 0:
        removable_order = np.argsort(-(counts - 1))
        for index in removable_order[: abs(remainder)]:
            counts[index] -= 1

    for indices, count in zip(group_indices, counts):
        count = min(int(count), len(indices))
        if count >= len(indices):
            selected.extend(int(index) for index in indices)
        else:
            sample_positions = np.linspace(0, len(indices) - 1, count, dtype=int)
            selected.extend(int(indices[position]) for position in sample_positions)
    return np.asarray(sorted(selected), dtype=int)


def _apply_3d_style(ax, theme: Theme, *, venue: str, title: str | bool | None, legend: bool) -> None:
    del venue
    figure = ax.figure
    figure.set_dpi(max(figure.dpi, 144))
    figure.patch.set_facecolor(theme.background)
    ax.set_facecolor(theme.background)
    ax.set_proj_type("ortho")
    ax.view_init(elev=23, azim=-48)

    pane_color = to_rgba(theme.background, 0.96)
    grid_color = to_rgba(theme.grid_color, min(theme.grid_alpha, 0.62))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(pane_color)
        axis.pane.set_edgecolor(theme.grid_color)
        axis._axinfo["grid"]["color"] = grid_color
        axis._axinfo["grid"]["linewidth"] = theme.grid_linewidth_pt
        axis._axinfo["grid"]["linestyle"] = ":"
        axis._axinfo["axisline"]["color"] = theme.foreground
        axis._axinfo["axisline"]["linewidth"] = theme.spine_linewidth_pt

    ax.tick_params(
        axis="both",
        colors=theme.foreground,
        labelsize=theme.tick_label_size_pt,
        width=theme.spine_linewidth_pt,
        length=2.8,
        pad=1.5,
    )
    for label in [ax.xaxis.label, ax.yaxis.label, ax.zaxis.label]:
        label.set_size(theme.axis_label_size_pt)
        label.set_color(theme.foreground)
        label.set_fontfamily(theme.font_family)
        label.set_fontweight("semibold")
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels(), *ax.get_zticklabels()]:
        tick_label.set_fontfamily(theme.font_family)
        tick_label.set_color(theme.foreground)

    if title is None:
        title = theme.titles
    if title is False:
        ax.set_title("")
    elif isinstance(title, str):
        ax.set_title(
            title,
            fontsize=theme.title_size_pt,
            color=theme.foreground,
            pad=7,
            fontfamily=theme.font_family,
            fontweight="semibold",
        )

    handles, labels = ax.get_legend_handles_labels()
    legend_artist = None
    if legend and handles:
        legend_artist = _add_figure_legend_handles(figure, handles, labels, theme)
    _apply_figure_grid_layout(
        figure,
        np.asarray([[ax]], dtype=object),
        legend_artist,
        left=0.02,
        right=0.98,
        top=0.96 if not ax.get_title() else 0.93,
        bottom=0.26 if legend_artist is not None else 0.06,
        wspace=0.0,
        hspace=0.0,
        legend_gap_pt=_FIGURE_3D_LEGEND_AXIS_GAP_PT,
    )


def _set_equal_3d_limits(ax, x_values: np.ndarray, y_values: np.ndarray, z_values: np.ndarray) -> None:
    centers = np.array(
        [
            (float(np.min(x_values)) + float(np.max(x_values))) / 2.0,
            (float(np.min(y_values)) + float(np.max(y_values))) / 2.0,
            (float(np.min(z_values)) + float(np.max(z_values))) / 2.0,
        ]
    )
    spans = np.array(
        [
            float(np.max(x_values) - np.min(x_values)),
            float(np.max(y_values) - np.min(y_values)),
            float(np.max(z_values) - np.min(z_values)),
        ]
    )
    radius = max(float(np.max(spans)) / 2.0, 1e-6) * 1.06
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)
    ax.set_box_aspect((1.0, 1.0, 1.0))


def _plot_sankey(
    ax,
    source_values: list[Any],
    target_values: list[Any],
    flow_values: list[Any] | None,
    hue_values: list[Any] | None,
    theme: Theme,
    *,
    value_labels: bool,
    highlight_label: Any | None,
    highlight_alpha: float,
    muted_alpha: float,
    explicit_layers: dict[str, int] | None = None,
) -> None:
    if flow_values is None:
        raise ValueError("kind='sankey' requires z as the flow value.")
    sources = [str(value) for value in source_values]
    targets = [str(value) for value in target_values]
    values = _numeric_array(flow_values, "z")
    if np.any(values < 0):
        raise ValueError("kind='sankey' requires non-negative z flow values.")
    positive = values > 0
    if not np.any(positive):
        raise ValueError("kind='sankey' requires at least one positive z flow value.")

    sources = [source for source, keep in zip(sources, positive) if keep]
    targets = [target for target, keep in zip(targets, positive) if keep]
    values = values[positive]
    if hue_values is None:
        groups = list(sources)
    else:
        groups = [str(group) for group, keep in zip(hue_values, positive) if keep]

    edges = _aggregate_sankey_edges(sources, targets, values, groups)
    node_order = list(dict.fromkeys([*sources, *targets]))
    if explicit_layers is None:
        layers = _sankey_layers(node_order, edges)
    else:
        layers = _validate_sankey_layer_map(node_order, edges, explicit_layers)
    node_values = _sankey_node_values(node_order, edges)
    node_boxes, global_scale, node_gap = _sankey_node_boxes(node_order, layers, node_values)
    node_boxes = _sankey_refine_node_boxes_by_flow(node_order, layers, edges, node_boxes, global_scale, node_gap)
    layer_extents = _sankey_layer_extents(node_boxes)
    group_order = list(dict.fromkeys(edge["group"] for edge in edges))
    group_color = {group: theme.categorical[index % len(theme.categorical)] for index, group in enumerate(group_order)}

    source_cursors = {node: node_boxes[node]["y1"] for node in node_order}
    target_cursors = {node: node_boxes[node]["y1"] for node in node_order}
    value_label_texts = []
    for edge in edges:
        source = edge["source"]
        target = edge["target"]
        value = float(edge["value"])
        group = edge["group"]
        height = max(value * global_scale, 0.0025)
        source_top = source_cursors[source]
        source_bottom = source_top - height
        target_top = target_cursors[target]
        target_bottom = target_top - height
        source_cursors[source] = source_bottom
        target_cursors[target] = target_bottom
        alpha = min(0.72, 0.42 * _alpha_for_label(group, highlight_label, highlight_alpha, muted_alpha))
        ribbon = _sankey_ribbon(
            node_boxes[source]["x1"],
            node_boxes[target]["x0"],
            source_top,
            source_bottom,
            target_top,
            target_bottom,
            color=group_color[group],
            alpha=alpha,
        )
        ribbon._tarchic_sankey_source = source
        ribbon._tarchic_sankey_target = target
        ribbon._tarchic_sankey_group = group
        ribbon._tarchic_sankey_value = value
        ribbon._tarchic_sankey_source_top = source_top
        ribbon._tarchic_sankey_source_bottom = source_bottom
        ribbon._tarchic_sankey_target_top = target_top
        ribbon._tarchic_sankey_target_bottom = target_bottom
        ax.add_patch(ribbon)
        if value_labels and height >= 0.018:
            label_spec = _sankey_flow_label_spec(
                source,
                target,
                layers,
                node_boxes,
                layer_extents,
                source_top,
                source_bottom,
                target_top,
                target_bottom,
            )
            text = ax.text(
                label_spec["x"],
                label_spec["y"],
                f"{value:g}",
                ha="center",
                va="center",
                fontsize=max(5.8, theme.legend_size_pt - 0.7),
                color=theme.foreground,
                fontfamily=theme.font_family,
                zorder=4.4,
                bbox={
                    "facecolor": theme.background,
                    "edgecolor": "none",
                    "alpha": 0.78,
                    "boxstyle": "square,pad=0.06",
                },
            )
            text._tarchic_sankey_value_label = True
            text._tarchic_sankey_value_lane = label_spec["lane"]
            text._tarchic_sankey_preferred_x = label_spec["x"]
            text._tarchic_sankey_preferred_y = label_spec["y"]
            text._tarchic_sankey_allowed_x0 = label_spec["x0"]
            text._tarchic_sankey_allowed_x1 = label_spec["x1"]
            value_label_texts.append(text)

    node_label_specs = _sankey_label_specs(node_order, node_boxes, theme)
    node_label_texts = []
    node_patches = {}
    for node in node_order:
        box = node_boxes[node]
        node_patch = Rectangle(
            (box["x0"], box["y0"]),
            box["x1"] - box["x0"],
            box["y1"] - box["y0"],
            facecolor=theme.background,
            edgecolor=theme.foreground,
            linewidth=0.75,
            zorder=5,
        )
        node_patch._tarchic_sankey_node = node
        ax.add_patch(node_patch)
        node_patches[node] = node_patch
        spec = node_label_specs[node]
        text = ax.text(
            spec["x"],
            spec["y"],
            spec["label"],
            ha="center",
            va="center",
            fontsize=spec["fontsize"],
            color=theme.foreground,
            fontfamily=theme.font_family,
            fontweight="semibold",
            zorder=6,
            clip_on=True,
        )
        text.set_clip_path(node_patch)
        text._tarchic_sankey_group = "node"
        text._tarchic_sankey_node = node
        text._tarchic_sankey_node_patch = node_patch
        node_label_texts.append(text)

    _fit_sankey_labels_inside_boxes(ax, node_label_texts, node_patches)
    _resolve_sankey_value_label_clashes(ax, value_label_texts, list(node_patches.values()))

    for group in group_order:
        alpha = _alpha_for_label(group, highlight_label, highlight_alpha, muted_alpha)
        _record_axis_legend_item(
            ax,
            Patch(
                facecolor=group_color[group],
                edgecolor=theme.foreground,
                linewidth=0.45,
                alpha=min(0.80, 0.58 * alpha),
            ),
            str(group),
        )


def _aggregate_sankey_edges(sources: list[str], targets: list[str], values: np.ndarray, groups: list[str]) -> list[dict[str, Any]]:
    aggregated: dict[tuple[str, str, str], float] = {}
    order: list[tuple[str, str, str]] = []
    for source, target, value, group in zip(sources, targets, values, groups):
        if source == target:
            raise ValueError("kind='sankey' requires source and target labels to differ for every flow.")
        key = (source, target, group)
        if key not in aggregated:
            order.append(key)
            aggregated[key] = 0.0
        aggregated[key] += float(value)
    return [{"source": source, "target": target, "group": group, "value": aggregated[(source, target, group)]} for source, target, group in order]


def _sankey_edges_from_layer_spec(
    layers: Any | None,
    connects_to: Any | None,
) -> tuple[list[str], list[str], list[float], list[str] | None, dict[str, int] | None]:
    layer_map = _normalize_sankey_layer_map(layers)
    edge_specs = _expand_sankey_connections(connects_to)
    if not edge_specs:
        raise ValueError("kind='sankey' with layers/connects_to requires at least one connection.")

    sources = [source for source, _target, _value, _group in edge_specs]
    targets = [target for _source, target, _value, _group in edge_specs]
    values = [value for _source, _target, value, _group in edge_specs]
    groups = [group for _source, _target, _value, group in edge_specs]
    if layer_map is not None:
        missing = [node for node in dict.fromkeys([*sources, *targets]) if node not in layer_map]
        if missing:
            preview = ", ".join(missing[:5])
            suffix = "" if len(missing) <= 5 else f", and {len(missing) - 5} more"
            raise ValueError(f"layers must include every Sankey node; missing: {preview}{suffix}.")
    hue_values = None if all(group is None for group in groups) else [group if group is not None else source for source, group in zip(sources, groups)]
    return sources, targets, values, hue_values, layer_map


def _normalize_sankey_layer_map(layers: Any | None) -> dict[str, int] | None:
    if layers is None:
        return None
    if isinstance(layers, Mapping):
        iterable = layers.values()
    else:
        try:
            iterable = list(layers)
        except TypeError as exc:
            raise ValueError("layers must be a sequence of layer node lists or a mapping of layer names to nodes.") from exc

    layer_map: dict[str, int] = {}
    for layer_index, layer_nodes in enumerate(iterable):
        for node in _sankey_layer_nodes(layer_nodes):
            node_label = str(node)
            if node_label in layer_map:
                raise ValueError(f"layers must list each Sankey node only once; {node_label!r} appears more than once.")
            layer_map[node_label] = layer_index
    if not layer_map:
        raise ValueError("layers must contain at least one Sankey node.")
    return layer_map


def _sankey_layer_nodes(layer_nodes: Any) -> list[Any]:
    if isinstance(layer_nodes, str):
        return [layer_nodes]
    if isinstance(layer_nodes, Mapping):
        if "nodes" in layer_nodes:
            return _sankey_layer_nodes(layer_nodes["nodes"])
        return list(layer_nodes.keys())
    try:
        return list(layer_nodes)
    except TypeError:
        return [layer_nodes]


def _expand_sankey_connections(connects_to: Any | None) -> list[tuple[str, str, float, str | None]]:
    if connects_to is None:
        return []
    edges: list[tuple[str, str, float, str | None]] = []
    if isinstance(connects_to, Mapping):
        for source, target_spec in connects_to.items():
            edges.extend(_expand_sankey_source_connections(str(source), target_spec))
    else:
        try:
            entries = list(connects_to)
        except TypeError as exc:
            raise ValueError("connects_to must be a source-target mapping or a sequence of edge declarations.") from exc
        for entry in entries:
            edges.extend(_expand_sankey_edge_entry(entry))
    return edges


def _expand_sankey_source_connections(source: str, target_spec: Any) -> list[tuple[str, str, float, str | None]]:
    if isinstance(target_spec, Mapping):
        target = _sankey_mapping_get(target_spec, ("target", "to", "connects_to"))
        if target is not None and not isinstance(target, Mapping):
            return [_sankey_edge_from_spec(source, str(target), target_spec)]
        return [_sankey_edge_from_spec(source, str(target), spec) for target, spec in target_spec.items()]
    if isinstance(target_spec, str):
        return [_sankey_edge_from_spec(source, target_spec, None)]
    if isinstance(target_spec, (list, tuple)):
        edges: list[tuple[str, str, float, str | None]] = []
        for item in target_spec:
            if isinstance(item, Mapping):
                target = _sankey_mapping_get(item, ("target", "to", "connects_to"))
                if target is None:
                    raise ValueError("connects_to target mappings require a 'target', 'to', or 'connects_to' key.")
                edges.append(_sankey_edge_from_spec(source, str(target), item))
            elif isinstance(item, str):
                edges.append(_sankey_edge_from_spec(source, item, None))
            elif isinstance(item, (list, tuple)) and 1 <= len(item) <= 3:
                target = str(item[0])
                spec = None if len(item) == 1 else item[1:]
                edges.append(_sankey_edge_from_spec(source, target, spec))
            else:
                raise ValueError("connects_to sequences must contain target labels, target tuples, or target mappings.")
        return edges
    raise ValueError("connects_to values must be target labels, target mappings, or target sequences.")


def _expand_sankey_edge_entry(entry: Any) -> list[tuple[str, str, float, str | None]]:
    if isinstance(entry, Mapping):
        source = _sankey_mapping_get(entry, ("source", "from"))
        target = _sankey_mapping_get(entry, ("target", "to", "connects_to"))
        if source is None or target is None:
            raise ValueError("connects_to edge mappings require source/from and target/to/connects_to keys.")
        return [_sankey_edge_from_spec(str(source), str(target), entry)]
    if isinstance(entry, (list, tuple)) and 2 <= len(entry) <= 4:
        source = str(entry[0])
        target = str(entry[1])
        spec = None if len(entry) == 2 else entry[2:]
        return [_sankey_edge_from_spec(source, target, spec)]
    raise ValueError("connects_to edge declarations must be mappings or tuples like (source, target, value, hue).")


def _sankey_edge_from_spec(source: str, target: str, spec: Any) -> tuple[str, str, float, str | None]:
    value: Any = 1.0
    group: Any | None = None
    if spec is None:
        pass
    elif isinstance(spec, Mapping):
        value = _sankey_mapping_get(spec, ("value", "count", "weight", "z"), default=1.0)
        group = _sankey_mapping_get(spec, ("hue", "class", "group"), default=None)
    elif isinstance(spec, (list, tuple)):
        if len(spec) == 1:
            value = spec[0]
        elif len(spec) == 2:
            value, group = spec
        else:
            raise ValueError("connects_to edge tuples use (value) or (value, hue) after the target.")
    else:
        value = spec
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("connects_to flow values must be numeric.") from exc
    return source, target, numeric_value, None if group is None else str(group)


def _sankey_mapping_get(values: Mapping[Any, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in values:
            return values[key]
    return default


def _sankey_layers(nodes: list[str], edges: list[dict[str, Any]]) -> dict[str, int]:
    incoming = {node: 0 for node in nodes}
    adjacency = {node: [] for node in nodes}
    for edge in edges:
        adjacency[edge["source"]].append(edge["target"])
        incoming[edge["target"]] += 1
    queue = [node for node in nodes if incoming[node] == 0]
    if not queue:
        raise ValueError("kind='sankey' requires an acyclic source-target flow graph.")
    layers = {node: 0 for node in queue}
    processed = 0
    while queue:
        node = queue.pop(0)
        processed += 1
        for target in adjacency[node]:
            layers[target] = max(layers.get(target, 0), layers[node] + 1)
            incoming[target] -= 1
            if incoming[target] == 0:
                queue.append(target)
    if processed != len(nodes):
        raise ValueError("kind='sankey' requires an acyclic source-target flow graph.")
    return layers


def _validate_sankey_layer_map(nodes: list[str], edges: list[dict[str, Any]], layer_map: dict[str, int]) -> dict[str, int]:
    missing = [node for node in nodes if node not in layer_map]
    if missing:
        preview = ", ".join(missing[:5])
        suffix = "" if len(missing) <= 5 else f", and {len(missing) - 5} more"
        raise ValueError(f"layers must include every Sankey node; missing: {preview}{suffix}.")
    layers = {node: int(layer_map[node]) for node in nodes}
    for edge in edges:
        source = edge["source"]
        target = edge["target"]
        if layers[target] <= layers[source]:
            raise ValueError("kind='sankey' layers/connects_to require every connection to move to a later layer.")
    return layers


def _sankey_node_values(nodes: list[str], edges: list[dict[str, Any]]) -> dict[str, float]:
    incoming = {node: 0.0 for node in nodes}
    outgoing = {node: 0.0 for node in nodes}
    for edge in edges:
        value = float(edge["value"])
        outgoing[edge["source"]] += value
        incoming[edge["target"]] += value
    return {node: max(incoming[node], outgoing[node], 1e-9) for node in nodes}


def _sankey_node_boxes(nodes: list[str], layers: dict[str, int], node_values: dict[str, float]) -> tuple[dict[str, dict[str, float]], float, float]:
    layer_values: dict[int, float] = {}
    layer_counts: dict[int, int] = {}
    nodes_by_layer: dict[int, list[str]] = {}
    for node in nodes:
        layer = layers[node]
        layer_values[layer] = layer_values.get(layer, 0.0) + node_values[node]
        layer_counts[layer] = layer_counts.get(layer, 0) + 1
        nodes_by_layer.setdefault(layer, []).append(node)
    usable_height = 0.86
    max_count = max(layer_counts.values())
    if max_count <= 1:
        gap = 0.0
    else:
        # Reserve a real separation band for category boxes, but never let gaps
        # consume the whole vertical grid when one layer is very dense.
        gap = min(0.034, usable_height * 0.28 / max_count)
    dense_slot = (usable_height - gap * max(0, max_count - 1)) / max(max_count, 1)
    min_node_height = max(0.004, min(0.070, dense_slot * 0.70))
    scale = _sankey_scale_with_min_node_height(nodes_by_layer, node_values, usable_height, gap, min_node_height)
    max_layer = max(layers.values())
    if max_layer == 0:
        node_width = 0.42
        left_center = right_center = 0.5
    else:
        layer_step = 0.90 / max_layer
        node_width = min(min(0.18, max(0.075, layer_step * 0.52)), layer_step * 0.68)
        left_center = 0.04 + node_width / 2.0
        right_center = 0.96 - node_width / 2.0
    boxes: dict[str, dict[str, float]] = {}
    for layer in range(max_layer + 1):
        layer_nodes = nodes_by_layer.get(layer, [])
        total_height = sum(max(node_values[node] * scale, min_node_height) for node in layer_nodes) + gap * max(0, len(layer_nodes) - 1)
        cursor = 0.5 + total_height / 2.0
        x_center = left_center if max_layer == 0 else left_center + (right_center - left_center) * layer / max_layer
        for node in layer_nodes:
            height = max(node_values[node] * scale, min_node_height)
            y1 = cursor
            y0 = cursor - height
            boxes[node] = {"x0": x_center - node_width / 2.0, "x1": x_center + node_width / 2.0, "y0": y0, "y1": y1, "layer": float(layer)}
            cursor = y0 - gap
    return boxes, scale, gap


def _sankey_refine_node_boxes_by_flow(
    nodes: list[str],
    layers: dict[str, int],
    edges: list[dict[str, Any]],
    boxes: dict[str, dict[str, float]],
    scale: float,
    gap: float,
) -> dict[str, dict[str, float]]:
    refined = {node: dict(box) for node, box in boxes.items()}
    for _pass in range(5):
        slots = _sankey_flow_slots(nodes, edges, refined, scale)
        desired = _sankey_flow_barycenters(nodes, refined, slots)
        desired = _sankey_apply_bypass_flow_clearance(nodes, layers, refined, slots, desired, gap)
        next_boxes = _sankey_repack_layers_by_center(nodes, layers, refined, desired, gap)
        max_shift = max(
            abs(_sankey_box_center(next_boxes[node]) - _sankey_box_center(refined[node]))
            for node in nodes
        )
        refined = next_boxes
        if max_shift < 0.001:
            break
    return refined


def _sankey_flow_slots(
    nodes: list[str],
    edges: list[dict[str, Any]],
    boxes: dict[str, dict[str, float]],
    scale: float,
) -> list[dict[str, Any]]:
    source_cursors = {node: boxes[node]["y1"] for node in nodes}
    target_cursors = {node: boxes[node]["y1"] for node in nodes}
    slots: list[dict[str, Any]] = []
    for edge in edges:
        source = edge["source"]
        target = edge["target"]
        value = float(edge["value"])
        height = max(value * scale, 0.0025)
        source_top = source_cursors[source]
        source_bottom = source_top - height
        target_top = target_cursors[target]
        target_bottom = target_top - height
        source_cursors[source] = source_bottom
        target_cursors[target] = target_bottom
        slots.append(
            {
                "source": source,
                "target": target,
                "value": value,
                "source_center": (source_top + source_bottom) / 2.0,
                "target_center": (target_top + target_bottom) / 2.0,
                "source_top": source_top,
                "source_bottom": source_bottom,
                "target_top": target_top,
                "target_bottom": target_bottom,
            }
        )
    return slots


def _sankey_flow_barycenters(
    nodes: list[str],
    boxes: dict[str, dict[str, float]],
    slots: list[dict[str, Any]],
) -> dict[str, float]:
    weighted = {node: 0.0 for node in nodes}
    totals = {node: 0.0 for node in nodes}
    for slot in slots:
        value = float(slot["value"])
        source = slot["source"]
        target = slot["target"]
        weighted[source] += float(slot["target_center"]) * value
        weighted[target] += float(slot["source_center"]) * value
        totals[source] += value
        totals[target] += value
    return {
        node: weighted[node] / totals[node] if totals[node] > 0 else _sankey_box_center(boxes[node])
        for node in nodes
    }


def _sankey_apply_bypass_flow_clearance(
    nodes: list[str],
    layers: dict[str, int],
    boxes: dict[str, dict[str, float]],
    slots: list[dict[str, Any]],
    desired: dict[str, float],
    gap: float,
) -> dict[str, float]:
    adjusted = dict(desired)
    clearance = max(0.028, gap * 0.85)
    for slot in slots:
        source = slot["source"]
        target = slot["target"]
        source_layer = layers[source]
        target_layer = layers[target]
        if target_layer <= source_layer + 1:
            continue
        band_low = min(float(slot["source_bottom"]), float(slot["target_bottom"]))
        band_high = max(float(slot["source_top"]), float(slot["target_top"]))
        band_center = (band_low + band_high) / 2.0
        for node in nodes:
            node_layer = layers[node]
            if node in {source, target} or not (source_layer < node_layer < target_layer):
                continue
            box = boxes[node]
            if box["y1"] <= band_low or box["y0"] >= band_high:
                continue
            height = box["y1"] - box["y0"]
            if desired[node] <= band_center:
                adjusted[node] = min(adjusted[node], band_low - clearance - height / 2.0)
            else:
                adjusted[node] = max(adjusted[node], band_high + clearance + height / 2.0)
    return adjusted


def _sankey_repack_layers_by_center(
    nodes: list[str],
    layers: dict[str, int],
    boxes: dict[str, dict[str, float]],
    desired: dict[str, float],
    gap: float,
) -> dict[str, dict[str, float]]:
    nodes_by_layer: dict[int, list[str]] = {}
    for node in nodes:
        nodes_by_layer.setdefault(layers[node], []).append(node)
    lower = min(box["y0"] for box in boxes.values())
    upper = max(box["y1"] for box in boxes.values())
    repacked = {node: dict(box) for node, box in boxes.items()}
    for layer_nodes in nodes_by_layer.values():
        centers = _sankey_pack_layer_centers(layer_nodes, boxes, desired, gap=gap, lower=lower, upper=upper)
        for node, center in centers.items():
            height = boxes[node]["y1"] - boxes[node]["y0"]
            repacked[node]["y0"] = center - height / 2.0
            repacked[node]["y1"] = center + height / 2.0
    return repacked


def _sankey_pack_layer_centers(
    layer_nodes: list[str],
    boxes: dict[str, dict[str, float]],
    desired: dict[str, float],
    *,
    gap: float,
    lower: float,
    upper: float,
) -> dict[str, float]:
    if not layer_nodes:
        return {}
    if len(layer_nodes) == 1:
        node = layer_nodes[0]
        height = boxes[node]["y1"] - boxes[node]["y0"]
        return {node: float(np.clip(desired[node], lower + height / 2.0, upper - height / 2.0))}

    heights = np.asarray([boxes[node]["y1"] - boxes[node]["y0"] for node in layer_nodes], dtype=float)
    min_centers = lower + heights / 2.0
    max_centers = upper - heights / 2.0
    centers = np.asarray([desired[node] for node in layer_nodes], dtype=float)
    centers = np.clip(centers, min_centers, max_centers)
    for _pass in range(4):
        for index in range(1, len(layer_nodes)):
            separation = (heights[index - 1] + heights[index]) / 2.0 + gap
            centers[index] = min(centers[index], centers[index - 1] - separation)
        if centers[-1] < min_centers[-1]:
            centers += min_centers[-1] - centers[-1]
        for index in range(len(layer_nodes) - 2, -1, -1):
            separation = (heights[index] + heights[index + 1]) / 2.0 + gap
            centers[index] = max(centers[index], centers[index + 1] + separation)
        if centers[0] > max_centers[0]:
            centers -= centers[0] - max_centers[0]
    if _sankey_layer_centers_overlap(centers, heights, gap) or centers[0] > max_centers[0] + 1e-9 or centers[-1] < min_centers[-1] - 1e-9:
        centers = _sankey_centered_layer_stack(layer_nodes, boxes, desired, gap=gap, lower=lower, upper=upper)
    return {node: float(center) for node, center in zip(layer_nodes, centers)}


def _sankey_box_center(box: dict[str, float]) -> float:
    return (box["y0"] + box["y1"]) / 2.0


def _sankey_layer_centers_overlap(centers: np.ndarray, heights: np.ndarray, gap: float) -> bool:
    for index in range(1, len(centers)):
        separation = (heights[index - 1] + heights[index]) / 2.0 + gap
        if centers[index - 1] - centers[index] < separation - 1e-9:
            return True
    return False


def _sankey_centered_layer_stack(
    layer_nodes: list[str],
    boxes: dict[str, dict[str, float]],
    desired: dict[str, float],
    *,
    gap: float,
    lower: float,
    upper: float,
) -> np.ndarray:
    heights = np.asarray([boxes[node]["y1"] - boxes[node]["y0"] for node in layer_nodes], dtype=float)
    total_height = float(np.sum(heights) + gap * max(0, len(layer_nodes) - 1))
    if total_height > upper - lower and len(layer_nodes) > 1:
        gap = max(0.0, (upper - lower - float(np.sum(heights))) / (len(layer_nodes) - 1))
        total_height = float(np.sum(heights) + gap * max(0, len(layer_nodes) - 1))
    relative = []
    cursor = total_height / 2.0
    for height in heights:
        relative.append(cursor - height / 2.0)
        cursor -= height + gap
    desired_center = float(np.average([desired[node] for node in layer_nodes], weights=np.maximum(heights, 1e-6)))
    group_center = float(np.clip(desired_center, lower + total_height / 2.0, upper - total_height / 2.0))
    return group_center + np.asarray(relative, dtype=float)


def _sankey_layer_extents(boxes: dict[str, dict[str, float]]) -> dict[int, dict[str, float]]:
    extents: dict[int, dict[str, float]] = {}
    for box in boxes.values():
        layer = int(box["layer"])
        current = extents.setdefault(layer, {"x0": box["x0"], "x1": box["x1"]})
        current["x0"] = min(current["x0"], box["x0"])
        current["x1"] = max(current["x1"], box["x1"])
    return extents


def _sankey_scale_with_min_node_height(
    nodes_by_layer: dict[int, list[str]],
    node_values: dict[str, float],
    usable_height: float,
    gap: float,
    min_node_height: float,
) -> float:
    raw_high = min(
        max(usable_height - gap * max(0, len(layer_nodes) - 1), 1e-6) / sum(node_values[node] for node in layer_nodes)
        for layer_nodes in nodes_by_layer.values()
        if layer_nodes
    )
    low = 0.0
    high = float(raw_high)
    for _pass in range(48):
        mid = (low + high) / 2.0
        fits = True
        for layer_nodes in nodes_by_layer.values():
            total = sum(max(node_values[node] * mid, min_node_height) for node in layer_nodes)
            total += gap * max(0, len(layer_nodes) - 1)
            if total > usable_height + 1e-12:
                fits = False
                break
        if fits:
            low = mid
        else:
            high = mid
    return max(low, 1e-6)


def _sankey_label_specs(nodes: list[str], boxes: dict[str, dict[str, float]], theme: Theme) -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {}
    for node in nodes:
        box = boxes[node]
        box_width = box["x1"] - box["x0"]
        box_height = box["y1"] - box["y0"]
        label = _wrap_sankey_label(node, _sankey_box_wrap_width(box_width))
        specs[node] = {
            "label": label,
            "fontsize": _sankey_initial_label_font(label, box_height, theme),
            "x": (box["x0"] + box["x1"]) / 2.0,
            "y": (box["y0"] + box["y1"]) / 2.0,
        }
    return specs


def _sankey_box_wrap_width(box_width: float) -> int:
    return max(4, min(18, int(box_width * 102)))


def _sankey_initial_label_font(label: str, box_height: float, theme: Theme) -> float:
    line_count = max(1, label.count("\n") + 1)
    return max(3.4, min(theme.legend_size_pt, box_height * 92.0 / line_count))


def _wrap_sankey_label(label: str, width: int) -> str:
    words = str(label).split()
    if not words:
        return str(label)
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) <= width:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return "\n".join(lines)


def _sankey_flow_label_spec(
    source: str,
    target: str,
    layers: dict[str, int],
    boxes: dict[str, dict[str, float]],
    layer_extents: dict[int, dict[str, float]],
    source_top: float,
    source_bottom: float,
    target_top: float,
    target_bottom: float,
) -> dict[str, float | int]:
    source_layer = layers[source]
    target_layer = layers[target]
    source_x = boxes[source]["x1"]
    target_x = boxes[target]["x0"]
    source_mid = (source_top + source_bottom) / 2.0
    target_mid = (target_top + target_bottom) / 2.0

    gaps = []
    for layer in range(source_layer, target_layer):
        left = layer_extents[layer]["x1"]
        right = layer_extents[layer + 1]["x0"]
        width = right - left
        if width > 0:
            preferred = (left + right) / 2.0
            midpoint = (source_x + target_x) / 2.0
            gaps.append((width, -abs(preferred - midpoint), layer, left, right))
    if gaps:
        _width, _distance, lane, left, right = max(gaps)
    else:
        lane = source_layer
        left = min(source_x, target_x)
        right = max(source_x, target_x)

    pad = min(0.014, max((right - left) * 0.12, 0.002))
    x0 = left + pad
    x1 = right - pad
    x = (x0 + x1) / 2.0 if x1 > x0 else (left + right) / 2.0
    span = target_x - source_x
    t = 0.5 if abs(span) < 1e-9 else float(np.clip((x - source_x) / span, 0.0, 1.0))
    y = (1.0 - t) * source_mid + t * target_mid
    return {"x": x, "y": y, "x0": x0, "x1": x1, "lane": lane}


def _fit_sankey_labels_inside_boxes(ax, texts: list[Any], node_patches: dict[str, Any] | None = None) -> None:
    if not texts:
        return
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    patches = node_patches or {str(getattr(patch, "_tarchic_sankey_node")): patch for patch in _sankey_node_patches(ax)}
    for text in texts:
        node = str(getattr(text, "_tarchic_sankey_node", ""))
        patch = patches.get(node)
        if patch is None:
            continue
        box = patch.get_bbox()
        text.set_position(((box.x0 + box.x1) / 2.0, (box.y0 + box.y1) / 2.0))
        text.set_clip_path(patch)

    for _pass in range(10):
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        changed = False
        for text in texts:
            node = str(getattr(text, "_tarchic_sankey_node", ""))
            patch = patches.get(node)
            if patch is None or not text.get_visible():
                continue
            text_box = text.get_window_extent(renderer)
            patch_box = patch.get_window_extent(renderer)
            max_width = max(patch_box.width * 0.84, 1.0)
            max_height = max(patch_box.height * 0.72, 1.0)
            if text_box.width <= max_width and text_box.height <= max_height:
                continue
            width_ratio = max_width / max(text_box.width, 1e-6)
            height_ratio = max_height / max(text_box.height, 1e-6)
            new_size = max(3.1, text.get_fontsize() * min(width_ratio, height_ratio, 0.94))
            if new_size < text.get_fontsize() - 0.03:
                text.set_fontsize(new_size)
                changed = True
        if not changed:
            return
    ax.figure.canvas.draw()


def _resolve_sankey_value_label_clashes(ax, texts: list[Any], node_patches: list[Any]) -> None:
    if not texts:
        return
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    for _pass in range(8):
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        _spread_sankey_value_labels_by_lane(ax, texts, renderer)
        changed = _move_sankey_value_labels_to_clear_x(ax, texts, node_patches, renderer)
        text_collisions = _sankey_text_collisions(texts, renderer)
        if text_collisions:
            changed = True
            for text in _unique_sankey_texts([label for pair in text_collisions for label in pair]):
                text.set_fontsize(max(4.2, text.get_fontsize() - 0.35))
        node_collisions = _sankey_text_node_collisions(texts, node_patches, renderer)
        if node_collisions:
            changed = True
            for text in _unique_sankey_texts([label for label, _node in node_collisions]):
                text.set_fontsize(max(4.2, text.get_fontsize() - 0.35))
        if not changed and not text_collisions and not node_collisions:
            return
    ax.figure.canvas.draw()


def _spread_sankey_value_labels_by_lane(ax, texts: list[Any], renderer) -> None:
    lanes: dict[Any, list[Any]] = {}
    for text in texts:
        lanes.setdefault(getattr(text, "_tarchic_sankey_value_lane", None), []).append(text)
    axes_box = ax.get_window_extent(renderer)
    if axes_box.height <= 0:
        return
    for lane_texts in lanes.values():
        if len(lane_texts) <= 1:
            continue
        max_height = max(text.get_window_extent(renderer).height for text in lane_texts if text.get_visible())
        min_gap = max(0.018, max_height / axes_box.height * 1.18)
        targets = {str(index): getattr(text, "_tarchic_sankey_preferred_y", text.get_position()[1]) for index, text in enumerate(lane_texts)}
        positions = _spread_sankey_positions(targets, min_gap=min_gap, lower=0.052, upper=0.948)
        for index, text in enumerate(lane_texts):
            text.set_y(positions[str(index)])


def _move_sankey_value_labels_to_clear_x(ax, texts: list[Any], node_patches: list[Any], renderer) -> bool:
    changed = False
    for text in texts:
        if not text.get_visible():
            continue
        text_box = text.get_window_extent(renderer).expanded(1.08, 1.18)
        obstacles = [
            patch.get_window_extent(renderer).expanded(1.015, 1.035)
            for patch in node_patches
            if text_box.y0 <= patch.get_window_extent(renderer).expanded(1.015, 1.035).y1
            and text_box.y1 >= patch.get_window_extent(renderer).expanded(1.015, 1.035).y0
        ]
        if obstacles and any(text_box.overlaps(obstacle) for obstacle in obstacles):
            x_value = _clear_sankey_value_label_x(ax, text, obstacles, renderer)
            if x_value is not None and abs(x_value - text.get_position()[0]) > 1e-5:
                text.set_x(x_value)
                changed = True
    return changed


def _clear_sankey_value_label_x(ax, text, obstacles: list[Any], renderer) -> float | None:
    y_value = text.get_position()[1]
    x0 = float(getattr(text, "_tarchic_sankey_allowed_x0", text.get_position()[0]))
    x1 = float(getattr(text, "_tarchic_sankey_allowed_x1", text.get_position()[0]))
    if x1 <= x0:
        return None
    start_px = ax.transData.transform((x0, y_value))[0]
    end_px = ax.transData.transform((x1, y_value))[0]
    low_px, high_px = sorted((start_px, end_px))
    text_width = text.get_window_extent(renderer).width
    pad = renderer.points_to_pixels(1.5)
    blocked = []
    for obstacle in obstacles:
        blocked.append((max(low_px, obstacle.x0 - text_width / 2.0 - pad), min(high_px, obstacle.x1 + text_width / 2.0 + pad)))
    segments = _subtract_intervals((low_px, high_px), blocked)
    if not segments:
        return None
    preferred_px = ax.transData.transform((float(getattr(text, "_tarchic_sankey_preferred_x", text.get_position()[0])), y_value))[0]
    segment = max(segments, key=lambda part: (part[1] - part[0], -(abs((part[0] + part[1]) / 2.0 - preferred_px))))
    target_px = float(np.clip(preferred_px, segment[0], segment[1]))
    if target_px - text_width / 2.0 < segment[0] or target_px + text_width / 2.0 > segment[1]:
        target_px = (segment[0] + segment[1]) / 2.0
    return float(ax.transData.inverted().transform((target_px, ax.transData.transform((0.0, y_value))[1]))[0])


def _subtract_intervals(bounds: tuple[float, float], blocked: list[tuple[float, float]]) -> list[tuple[float, float]]:
    segments = [bounds]
    for low, high in sorted(blocked):
        if high <= low:
            continue
        next_segments = []
        for start, end in segments:
            if high <= start or low >= end:
                next_segments.append((start, end))
                continue
            if low > start:
                next_segments.append((start, low))
            if high < end:
                next_segments.append((high, end))
        segments = next_segments
    return [(start, end) for start, end in segments if end - start > 1.0]


def _spread_sankey_positions(targets: dict[str, float], *, min_gap: float, lower: float, upper: float) -> dict[str, float]:
    if not targets:
        return {}
    ordered = sorted(targets, key=targets.get)
    if len(ordered) == 1:
        return {ordered[0]: float(np.clip(targets[ordered[0]], lower, upper))}
    if min_gap * (len(ordered) - 1) > upper - lower:
        values = np.linspace(lower, upper, len(ordered))
        return {node: float(value) for node, value in zip(ordered, values)}

    positions = np.asarray([targets[node] for node in ordered], dtype=float)
    positions = np.clip(positions, lower, upper)
    for index in range(1, len(positions)):
        positions[index] = max(positions[index], positions[index - 1] + min_gap)
    if positions[-1] > upper:
        positions -= positions[-1] - upper
    for index in range(len(positions) - 2, -1, -1):
        positions[index] = min(positions[index], positions[index + 1] - min_gap)
    if positions[0] < lower:
        positions += lower - positions[0]
    return {node: float(value) for node, value in zip(ordered, positions)}


def _resolve_sankey_label_clashes(ax, texts: list[Any], node_patches: list[Any] | None = None) -> None:
    if not texts:
        return
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    node_patches = node_patches or []
    for pass_index in range(8):
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        collisions = _sankey_text_collisions(texts, renderer)
        node_collisions = _sankey_text_node_collisions(texts, node_patches, renderer)
        if not collisions and not node_collisions:
            return
        collided = _unique_sankey_texts([text for pair in collisions for text in pair] + [text for text, _patch in node_collisions])
        for text in collided:
            text.set_fontsize(max(4.2, text.get_fontsize() - 0.45))
        _push_sankey_labels_outward(ax, node_collisions, renderer)
        groups: dict[Any, list[Any]] = {}
        for text in texts:
            groups.setdefault(getattr(text, "_tarchic_sankey_group", None), []).append(text)
        for group_texts in groups.values():
            gap = max(0.018, _sankey_text_gap(group_texts, renderer, ax) * (1.02 + 0.06 * pass_index))
            targets = {str(index): getattr(text, "_tarchic_sankey_target_y", text.get_position()[1]) for index, text in enumerate(group_texts)}
            positions = _spread_sankey_positions(targets, min_gap=gap, lower=0.052, upper=0.948)
            for index, text in enumerate(group_texts):
                y_value = positions[str(index)]
                text.set_y(y_value)
                connector = getattr(text, "_tarchic_sankey_connector", None)
                if connector is not None:
                    connector.set_data(
                        [getattr(text, "_tarchic_sankey_anchor_x"), getattr(text, "_tarchic_sankey_label_x")],
                        [getattr(text, "_tarchic_sankey_target_y"), y_value],
                    )
    ax.figure.canvas.draw()


def _sankey_node_patches(ax) -> list[Any]:
    return [patch for patch in ax.patches if getattr(patch, "_tarchic_sankey_node", None) is not None]


def _unique_sankey_texts(texts: list[Any]) -> list[Any]:
    unique: list[Any] = []
    seen: set[int] = set()
    for text in texts:
        marker = id(text)
        if marker not in seen:
            seen.add(marker)
            unique.append(text)
    return unique


def _sankey_text_collisions(texts: list[Any], renderer) -> list[tuple[Any, Any]]:
    boxes = [(text, text.get_window_extent(renderer).expanded(1.02, 1.08)) for text in texts if text.get_visible()]
    collisions: list[tuple[Any, Any]] = []
    for index, (left_text, left_box) in enumerate(boxes):
        for right_text, right_box in boxes[index + 1 :]:
            if left_box.overlaps(right_box):
                collisions.append((left_text, right_text))
    return collisions


def _sankey_text_node_collisions(texts: list[Any], node_patches: list[Any], renderer) -> list[tuple[Any, Any]]:
    node_boxes = [(patch, patch.get_window_extent(renderer).expanded(1.015, 1.035)) for patch in node_patches]
    collisions: list[tuple[Any, Any]] = []
    for text in texts:
        if not text.get_visible():
            continue
        text_box = text.get_window_extent(renderer).expanded(1.01, 1.04)
        for patch, node_box in node_boxes:
            if text_box.overlaps(node_box):
                collisions.append((text, patch))
    return collisions


def _sankey_text_gap(texts: list[Any], renderer, ax) -> float:
    if not texts:
        return 0.018
    axes_box = ax.get_window_extent(renderer)
    if axes_box.height <= 0:
        return 0.018
    max_height = max(text.get_window_extent(renderer).height for text in texts if text.get_visible())
    return max(0.018, max_height / axes_box.height)


def _push_sankey_labels_outward(ax, collisions: list[tuple[Any, Any]], renderer) -> None:
    if not collisions:
        return
    axes_box = ax.get_window_extent(renderer)
    if axes_box.width <= 0:
        return
    step = renderer.points_to_pixels(3.0) / axes_box.width
    for text, _patch in collisions:
        side = getattr(text, "_tarchic_sankey_side", "right")
        label_x = float(getattr(text, "_tarchic_sankey_label_x", text.get_position()[0]))
        if side == "left":
            label_x -= step
        else:
            label_x += step
        text.set_x(label_x)
        text._tarchic_sankey_label_x = label_x
        connector = getattr(text, "_tarchic_sankey_connector", None)
        if connector is not None:
            connector.set_data(
                [getattr(text, "_tarchic_sankey_anchor_x"), label_x],
                [getattr(text, "_tarchic_sankey_target_y"), text.get_position()[1]],
            )


def _sankey_ribbon(
    source_x: float,
    target_x: float,
    source_top: float,
    source_bottom: float,
    target_top: float,
    target_bottom: float,
    *,
    color: str,
    alpha: float,
) -> PathPatch:
    control = max((target_x - source_x) * 0.52, 0.04)
    vertices = [
        (source_x, source_top),
        (source_x + control, source_top),
        (target_x - control, target_top),
        (target_x, target_top),
        (target_x, target_bottom),
        (target_x - control, target_bottom),
        (source_x + control, source_bottom),
        (source_x, source_bottom),
        (source_x, source_top),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    patch = PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor=color, linewidth=0.0, alpha=alpha, zorder=2)
    patch._tarchic_preserve_linewidth = True
    return patch


def _apply_sankey_style(ax, theme: Theme, *, title: str | bool | None, legend: bool) -> None:
    fig = ax.figure
    fig.set_dpi(max(fig.dpi, 144))
    fig.patch.set_facecolor(theme.background)
    ax.set_facecolor(theme.background)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_axis_off()
    if title is None:
        title = theme.titles
    if title is False:
        ax.set_title("")
    elif isinstance(title, str):
        ax.set_title(
            title,
            fontsize=theme.title_size_pt,
            color=theme.foreground,
            pad=7,
            fontfamily=theme.font_family,
            fontweight="semibold",
        )
    items = list(getattr(ax, "_tarchic_legend_items", ()))
    legend_artist = None
    if legend and items:
        handles, labels = zip(*items)
        legend_artist = _add_figure_legend_handles(fig, handles, labels, theme)
    _apply_figure_grid_layout(
        fig,
        np.asarray([[ax]], dtype=object),
        legend_artist,
        left=0.04,
        right=0.96,
        top=0.96 if not ax.get_title() else 0.92,
        bottom=0.16 if legend_artist is not None else 0.06,
        wspace=0.0,
        hspace=0.0,
    )
    _fit_sankey_labels_inside_boxes(
        ax,
        [text for text in ax.texts if getattr(text, "_tarchic_sankey_node", None) is not None],
    )
    _resolve_sankey_value_label_clashes(
        ax,
        [text for text in ax.texts if getattr(text, "_tarchic_sankey_value_label", False)],
        _sankey_node_patches(ax),
    )


def _confidence_legend_label(*, label: str | None, ci_label: str | bool | None) -> str | None:
    if ci_label is False:
        return None
    if isinstance(ci_label, str):
        if label:
            return f"{label} {ci_label}"
        return ci_label
    if label:
        return f"{label} confidence interval"
    return "Confidence interval"


def _plot_one(
    ax,
    kind: str,
    x_values: list[Any],
    y_values: list[Any],
    *,
    color: str,
    label: str | None = None,
    error_values: list[Any] | None = None,
    ci_values: list[Any] | None = None,
    ci_low_values: list[Any] | None = None,
    ci_high_values: list[Any] | None = None,
    ci_alpha: float = 0.16,
    ci_label: str | bool | None = None,
    bar_decoration: str | list[str] | tuple[str, ...] | None = None,
    bar_style: Any | None = None,
    hatch: bool | str | list[str] | tuple[str, ...] | dict[Any, str] | None = None,
    value_labels: bool = False,
    reference: float | None = None,
    reference_label: str | bool | None = None,
    reference_style: Mapping[str, Any] | None = None,
    zero_baseline: bool = False,
    alpha: float = 1.0,
) -> list[Any] | np.ndarray:
    if kind == "line":
        bounds = _confidence_bounds(
            y_values,
            ci_values=ci_values,
            ci_low_values=ci_low_values,
            ci_high_values=ci_high_values,
        )
        plot_x = _line_x_values(ax, x_values, force_positions=bounds is not None)
        ax.plot(plot_x, y_values, marker="o", color=color, label=label, alpha=alpha, zorder=3)
        if bounds is not None:
            band_label = _confidence_legend_label(label=label, ci_label=ci_label)
            _plot_confidence_band(ax, plot_x, bounds, color=color, alpha=ci_alpha * alpha, label=band_label)
        return plot_x
    elif kind == "step":
        bounds = _confidence_bounds(
            y_values,
            ci_values=ci_values,
            ci_low_values=ci_low_values,
            ci_high_values=ci_high_values,
        )
        plot_x = _line_x_values(ax, x_values, force_positions=bounds is not None)
        ax.step(plot_x, y_values, where="mid", color=color, label=label, alpha=alpha, zorder=3)
        ax.scatter(plot_x, y_values, color=color, s=16, alpha=alpha, edgecolor="white", linewidth=0.45, zorder=3.2)
        if bounds is not None:
            band_label = _confidence_legend_label(label=label, ci_label=ci_label)
            _plot_confidence_band(ax, plot_x, bounds, color=color, alpha=ci_alpha * alpha, step="mid", label=band_label)
        return plot_x
    elif kind == "area":
        _numeric_array(y_values, "y")
        ax.plot(x_values, y_values, color=color, label=label, alpha=alpha)
        ax.fill_between(x_values, y_values, color=color, alpha=0.18 * alpha)
        if zero_baseline:
            _enforce_zero_baseline(ax)
    elif kind == "scatter":
        ax.scatter(x_values, y_values, color=color, label=label, edgecolor="white", linewidth=0.45, alpha=alpha)
    elif kind == "bar":
        _numeric_array(y_values, "y")
        bars = ax.bar(x_values, y_values, color=color, label=label, alpha=alpha)
        _decorate_bars(
            ax,
            bars,
            bar_decoration,
            color=color,
            value_labels=value_labels,
            reference=reference,
            reference_label=reference_label,
            reference_style=reference_style,
            bar_style=bar_style,
            contexts=_bar_contexts(x_values, y_values),
            hatches=_resolve_hatches(hatch, len(bars), labels=x_values),
        )
        if zero_baseline:
            _enforce_zero_baseline(ax)
    elif kind == "barh":
        _numeric_array(y_values, "y")
        bars = ax.barh(x_values, y_values, color=color, label=label, alpha=alpha)
        _decorate_bars(
            ax,
            bars,
            bar_decoration,
            color=color,
            horizontal=True,
            value_labels=value_labels,
            reference=reference,
            reference_label=reference_label,
            reference_style=reference_style,
            bar_style=bar_style,
            contexts=_bar_contexts(x_values, y_values),
            hatches=_resolve_hatches(hatch, len(bars), labels=x_values),
        )
        if zero_baseline:
            _enforce_zero_baseline(ax, horizontal=True)
    elif kind == "lollipop":
        _numeric_array(y_values, "y")
        positions = np.arange(len(x_values)) if _has_non_numeric(x_values) else x_values
        ax.vlines(positions, 0, y_values, color=color, alpha=0.82 * alpha, linewidth=1.2)
        ax.scatter(positions, y_values, color=color, label=label, zorder=3, alpha=alpha, edgecolor="white", linewidth=0.45)
        if positions is not x_values:
            ax.set_xticks(positions)
            ax.set_xticklabels([str(value) for value in x_values])
        if zero_baseline:
            _enforce_zero_baseline(ax)
    elif kind == "errorbar":
        if error_values is None:
            raise ValueError("kind='errorbar' requires error_y.")
        _numeric_array(y_values, "y")
        _numeric_array(error_values, "error_y")
        ax.errorbar(
            x_values,
            y_values,
            yerr=error_values,
            marker="o",
            color=color,
            label=label,
            capsize=2.5,
            elinewidth=0.85,
            capthick=0.85,
            alpha=alpha,
        )
    else:
        raise ValueError(
            "kind must be one of: line, step, area, scatter, scatter3d, sankey, bar, barh, "
            "lollipop, errorbar, hist, box, violin, raincloud, heatmap, vector_field, stream, corr, "
            "stacked_bar, waterfall, table_bar, pareto, dual_axis."
        )
    return x_values


def _plot_grouped_bars(
    ax,
    x_values: list[Any],
    y_values: list[Any],
    hue_values: list[Any],
    colors: list[str],
    *,
    bar_decoration: str | list[str] | tuple[str, ...] | None = None,
    bar_style: Any | None = None,
    hatch: bool | str | list[str] | tuple[str, ...] | dict[Any, str] | None = None,
    value_labels: bool = False,
    reference: float | None = None,
    reference_label: str | bool | None = None,
    reference_style: Mapping[str, Any] | None = None,
    zero_baseline: bool = True,
    highlight_label: Any | None = None,
    highlight_alpha: float = 1.0,
    muted_alpha: float = 0.5,
) -> None:
    categories = list(dict.fromkeys(x_values))
    groups = list(dict.fromkeys(hue_values))
    group_hatches = _resolve_hatches(hatch, len(groups), labels=groups)
    positions = np.arange(len(categories), dtype=float)
    bar_width = 0.82 / max(1, len(groups))

    for group_index, group in enumerate(groups):
        alpha = _alpha_for_label(group, highlight_label, highlight_alpha, muted_alpha)
        values_by_category = {
            category: value
            for category, value, hue in zip(x_values, y_values, hue_values)
            if hue == group
        }
        offsets = positions - 0.41 + bar_width / 2 + group_index * bar_width
        heights = [values_by_category.get(category, np.nan) for category in categories]
        _numeric_array(heights, "y")
        bars = ax.bar(
            offsets,
            heights,
            width=bar_width,
            color=colors[group_index % len(colors)],
            label=str(group),
            alpha=alpha,
        )
        _decorate_bars(
            ax,
            bars,
            bar_decoration,
            color=colors[group_index % len(colors)],
            value_labels=value_labels,
            reference=reference if group_index == 0 else None,
            reference_label=reference_label,
            reference_style=reference_style,
            bar_style=bar_style,
            contexts=_bar_contexts(
                categories,
                heights,
                hue_values=[group] * len(categories),
                groups=groups,
                group_index=group_index,
            ),
            hatches=[group_hatches[group_index]] * len(bars),
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([str(category) for category in categories])
    if zero_baseline:
        _enforce_zero_baseline(ax)


def _plot_table_bar(
    ax,
    data: Any,
    x_key: Any,
    y_key: Any,
    x_values: list[Any],
    y_values: list[Any],
    table_columns: list[Any] | tuple[Any, ...] | None,
    theme: Theme,
    *,
    highlight_label: Any | None = None,
    highlight_alpha: float = 1.0,
    muted_alpha: float = 0.5,
) -> None:
    values = np.asarray(x_values, dtype=float)
    _numeric_array(values, "x")
    labels = [str(value) for value in y_values]
    positions = np.arange(len(values))
    colors = [theme.categorical[index % len(theme.categorical)] for index in range(len(values))]

    alphas = [_alpha_for_label(label, highlight_label, highlight_alpha, muted_alpha) for label in labels]
    bars = ax.barh(positions, values, color=colors)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)
    _decorate_bars(ax, bars, ["shadow", "line"], color=theme.foreground, horizontal=True, value_labels=True)
    _record_categorical_color_legend(
        ax,
        labels,
        theme,
        highlight_label=highlight_label,
        highlight_alpha=highlight_alpha,
        muted_alpha=muted_alpha,
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    _enforce_zero_baseline(ax, horizontal=True)

    columns = list(table_columns or [])
    if columns:
        table_values = [_column(data, column, role=f"table_columns[{column!r}]") for column in columns]
        _validate_lengths("table_bar", {str(column): values for column, values in zip(columns, table_values)} | {"y": y_values})
        cell_text = [[_format_table_value(values[row]) for values in table_values] for row in range(len(labels))]
        table = ax.table(
            cellText=cell_text,
            rowLabels=labels,
            colLabels=[_label_from_key(column) for column in columns],
            loc="left",
            bbox=(-0.88, 0.0, 0.74, 1.0),
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.6)
        table.scale(1.0, 1.08)
        for cell in table.get_celld().values():
            cell.set_edgecolor(theme.grid_color)
            cell.set_linewidth(0.45)
            cell.set_facecolor(theme.background)
            cell.get_text().set_color(theme.foreground)
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)


def _decorate_bars(
    ax,
    bars,
    decoration: str | list[str] | tuple[str, ...] | None,
    *,
    color: str,
    horizontal: bool = False,
    value_labels: bool = False,
    reference: float | None = None,
    reference_label: str | bool | None = None,
    reference_style: Mapping[str, Any] | None = None,
    bar_style: Any | None = None,
    contexts: list[dict[str, Any]] | None = None,
    hatches: list[str] | None = None,
) -> None:
    bar_container = bars
    bars = list(bars)
    contexts = contexts or _bar_contexts(
        list(range(len(bars))),
        [bar.get_width() if horizontal else bar.get_height() for bar in bars],
    )
    hatches = hatches or [""] * len(bars)
    line_groups: dict[str, list[Any]] = {}

    for index, bar in enumerate(bars):
        context = contexts[index] if index < len(contexts) else _bar_context(index=index, category=index)
        style = _resolve_bar_style(bar_style, context)
        base_color = str(style.get("facecolor", style.get("color", color)))
        if "facecolor" in style or "color" in style:
            bar.set_facecolor(base_color)
        if "alpha" in style:
            bar.set_alpha(float(style["alpha"]))
        if "zorder" in style:
            bar.set_zorder(float(style["zorder"]))

        per_bar_decoration = style.get("decoration", style.get("bar_decoration", decoration))
        options = _decoration_options(per_bar_decoration)
        if "clean" in options or "none" in options:
            bar.set_hatch("")
            bar.set_edgecolor(base_color)
            bar.set_linewidth(0.0)
            bar._tarchic_preserve_linewidth = True
            options = options - {"clean", "none"}
        if "shadow" in options:
            _add_bar_shadows(ax, [bar], horizontal=horizontal)
        if "stripe" in options or "stripes" in options:
            bar.set_hatch("///")
            bar.set_edgecolor("#ffffff")
            bar.set_linewidth(0.0)
            bar._tarchic_preserve_linewidth = True
        if "dot" in options or "dots" in options:
            bar.set_hatch("...")
            bar.set_edgecolor("#ffffff")
            bar.set_linewidth(0.0)
            bar._tarchic_preserve_linewidth = True
        if "outline" in options:
            bar.set_edgecolor("#24272c")
            bar.set_linewidth(0.65)
            bar._tarchic_preserve_linewidth = True

        hatch_pattern = style.get("hatch", hatches[index] if index < len(hatches) else "")
        if hatch_pattern is not None:
            hatch_text = str(hatch_pattern)
            if hatch_text:
                bar.set_hatch(hatch_text)
                bar.set_edgecolor("#24272c")
                bar.set_linewidth(max(float(bar.get_linewidth()), 0.55))
                bar._tarchic_preserve_linewidth = True
            elif "hatch" in style:
                bar.set_hatch("")

        if "edgecolor" in style:
            bar.set_edgecolor(str(style["edgecolor"]))
        if "linewidth" in style:
            bar.set_linewidth(float(style["linewidth"]))
            bar._tarchic_preserve_linewidth = True
        if "linestyle" in style:
            bar.set_linestyle(str(style["linestyle"]))
        if "line" in options:
            line_color = str(style.get("line_color", color))
            line_groups.setdefault(line_color, []).append(bar)
        legend_label = _bar_style_legend_label(style, context)
        if legend_label is not None:
            _record_axis_legend_item(
                ax,
                _bar_style_legend_handle(bar, legend_label, options=options, style=style, base_color=base_color),
                legend_label,
            )

    for line_color, line_bars in line_groups.items():
        _add_bar_line(ax, line_bars, color=line_color, horizontal=horizontal)
    if value_labels:
        ax.bar_label(bar_container, fmt="%.2f", padding=2, fontsize=7)
    if reference is not None:
        if horizontal:
            _add_reference_line(ax, reference, label=reference_label, style=reference_style, orientation="vertical")
        else:
            _add_reference_line(ax, reference, label=reference_label, style=reference_style)


def _bar_contexts(
    categories: list[Any],
    values: list[Any] | np.ndarray,
    *,
    hue_values: list[Any] | None = None,
    groups: list[Any] | None = None,
    group_index: int | None = None,
) -> list[dict[str, Any]]:
    group_count = len(groups) if groups else 1
    contexts = []
    for category_index, category in enumerate(categories):
        hue = hue_values[category_index] if hue_values is not None else None
        resolved_group_index = group_index
        if resolved_group_index is None and groups is not None and hue in groups:
            resolved_group_index = groups.index(hue)
        contexts.append(
            _bar_context(
                index=category_index * group_count + (resolved_group_index or 0),
                category=category,
                value=values[category_index],
                hue=hue,
                category_index=category_index,
                group_index=resolved_group_index,
                category_count=len(categories),
                group_count=group_count,
            )
        )
    return contexts


def _bar_context(
    *,
    index: int,
    category: Any,
    value: Any | None = None,
    hue: Any | None = None,
    category_index: int | None = None,
    group_index: int | None = None,
    category_count: int | None = None,
    group_count: int | None = None,
) -> dict[str, Any]:
    return {
        "index": index,
        "bar_index": index,
        "category": category,
        "x": category,
        "value": value,
        "y": value,
        "hue": hue,
        "group": hue,
        "category_index": category_index if category_index is not None else index,
        "group_index": group_index if group_index is not None else 0,
        "category_count": category_count,
        "group_count": group_count or 1,
    }


def _resolve_bar_style(bar_style: Any | None, context: dict[str, Any]) -> dict[str, Any]:
    if bar_style is None:
        return {}
    if callable(bar_style):
        try:
            style = bar_style(**context)
        except TypeError:
            style = bar_style(context)
        resolved = _normalize_bar_style(style, context)
        if _style_has_extra_legend_request(resolved):
            resolved["_tarchic_legend_scope"] = "callable"
        return resolved
    if isinstance(bar_style, Mapping):
        resolved: dict[str, Any] = {}
        for key in ("default", "*"):
            _merge_bar_style(resolved, bar_style.get(key), context, scope="default")

        category = context.get("category")
        hue = context.get("hue")
        category_index = context.get("category_index")
        group_index = context.get("group_index")
        index = context.get("index")

        if hue is not None:
            for key in (hue, str(hue), group_index, str(group_index)):
                if key in bar_style:
                    _merge_bar_style(resolved, bar_style[key], context, scope="hue")
        for key in (category, str(category), category_index, str(category_index)):
            if key in bar_style:
                _merge_category_bar_style(resolved, bar_style[key], hue, group_index, context)
        for key in ((category, hue), (str(category), str(hue)), (category_index, group_index), (str(category_index), str(group_index)), index, str(index)):
            if key in bar_style:
                _merge_bar_style(resolved, bar_style[key], context, scope="bar")
        return resolved
    if isinstance(bar_style, (list, tuple)):
        style = _normalize_bar_style(_style_from_sequence(bar_style, context), context)
        if _style_has_extra_legend_request(style):
            style["_tarchic_legend_scope"] = "sequence"
        return style
    raise TypeError(
        "bar_style must be a mapping, a list/tuple, a callable, or None. "
        "For grouped bars use keys like ('Category', 'Hue') or {'Category': {'Hue': {...}}}."
    )


def _style_from_sequence(bar_style: list[Any] | tuple[Any, ...], context: dict[str, Any]) -> Any:
    category_index = int(context.get("category_index") or 0)
    group_index = int(context.get("group_index") or 0)
    group_count = int(context.get("group_count") or 1)
    if bar_style and all(isinstance(row, (list, tuple)) for row in bar_style):
        if category_index >= len(bar_style):
            return None
        row = bar_style[category_index]
        return row[group_index] if group_index < len(row) else None
    flat_index = category_index * group_count + group_index
    return bar_style[flat_index] if flat_index < len(bar_style) else None


def _merge_category_bar_style(resolved: dict[str, Any], value: Any, hue: Any, group_index: Any, context: dict[str, Any]) -> None:
    if _is_bar_style_spec(value):
        _merge_bar_style(resolved, value, context, scope="category")
        return
    if isinstance(value, Mapping):
        for key in (hue, str(hue), group_index, str(group_index), "default", "*"):
            if key in value:
                scope = "category" if key in {"default", "*"} else "bar"
                _merge_bar_style(resolved, value[key], context, scope=scope)
                return
    _merge_bar_style(resolved, value, context, scope="category")


def _merge_bar_style(resolved: dict[str, Any], value: Any, context: dict[str, Any], *, scope: str | None = None) -> None:
    style = _normalize_bar_style(value, context)
    if style:
        resolved.update(style)
        if scope is not None and _style_has_extra_legend_request(style):
            resolved["_tarchic_legend_scope"] = scope


def _normalize_bar_style(value: Any, context: dict[str, Any]) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        return {"decoration": value}
    if isinstance(value, (list, tuple)):
        return {"decoration": list(value)}
    if not isinstance(value, Mapping):
        raise TypeError(
            f"bar_style for bar index {context.get('index')} must resolve to a dict, decoration string/list, or None."
        )
    return dict(value)


def _is_bar_style_spec(value: Any) -> bool:
    return isinstance(value, Mapping) and any(str(key).lower().strip() in _BAR_STYLE_KEYS for key in value)


def _style_has_extra_legend_request(style: Mapping[str, Any]) -> bool:
    return bool(_BAR_STYLE_LEGEND_KEYS.intersection(style) or _BAR_STYLE_VISUAL_LEGEND_KEYS.intersection(style))


def _bar_style_legend_label(style: Mapping[str, Any], context: Mapping[str, Any]) -> str | None:
    legend_value = style.get("legend")
    if legend_value is False or style.get("show_legend") is False:
        return None
    for key in ("legend_label", "label"):
        value = style.get(key)
        if value is not None and value is not False:
            return str(value)
    if isinstance(legend_value, str):
        return legend_value

    scope = style.get("_tarchic_legend_scope")
    explicit = legend_value is True or style.get("show_legend") is True
    automatic_scope = scope in {"bar", "category", "sequence", "callable"}
    if not explicit and not automatic_scope:
        return None
    if not explicit and not _BAR_STYLE_VISUAL_LEGEND_KEYS.intersection(style):
        return None
    if scope == "category":
        category = context.get("category")
        return str(category) if category is not None else _default_bar_style_legend_label(context)
    return _default_bar_style_legend_label(context)


def _default_bar_style_legend_label(context: Mapping[str, Any]) -> str:
    category = context.get("category")
    hue = context.get("hue")
    if category is not None and hue is not None:
        return f"{category} - {hue}"
    if category is not None:
        return str(category)
    index = int(context.get("index") or 0)
    return f"Bar {index + 1}"


def _bar_style_legend_handle(bar, label: str, *, options: set[str], style: Mapping[str, Any], base_color: str):
    edgecolor = bar.get_edgecolor()
    linewidth = float(bar.get_linewidth())
    if "line" in options and linewidth <= 0:
        edgecolor = str(style.get("line_color", base_color))
        linewidth = 0.85
    return Patch(
        facecolor=bar.get_facecolor(),
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=bar.get_linestyle(),
        hatch=bar.get_hatch(),
        alpha=bar.get_alpha(),
        label=label,
    )


def _record_axis_legend_item(ax, handle, label: str) -> None:
    items = list(getattr(ax, "_tarchic_legend_items", ()))
    if any(existing_label == label for _existing_handle, existing_label in items):
        return
    items.append((handle, label))
    ax._tarchic_legend_items = tuple(items)


def _record_categorical_color_legend(
    ax,
    labels: list[Any],
    theme: Theme,
    *,
    highlight_label: Any | None = None,
    highlight_alpha: float = 1.0,
    muted_alpha: float = 0.5,
) -> None:
    for index, label in enumerate(labels):
        color = theme.categorical[index % len(theme.categorical)]
        alpha = _alpha_for_label(label, highlight_label, highlight_alpha, muted_alpha)
        handle = Patch(
            facecolor=color,
            edgecolor=theme.foreground,
            linewidth=0.65,
            alpha=alpha,
            label=str(label),
        )
        _record_axis_legend_item(ax, handle, str(label))


def _style_colorbar(colorbar, theme: Theme, *, label: str) -> None:
    colorbar.ax.tick_params(
        colors=theme.foreground,
        labelsize=theme.legend_size_pt,
        width=theme.spine_linewidth_pt,
        length=2.2,
    )
    colorbar.set_label(
        label,
        fontsize=theme.legend_size_pt,
        color=theme.foreground,
        fontfamily=theme.font_family,
        fontweight="semibold",
    )
    colorbar.outline.set_edgecolor(theme.grid_color)
    colorbar.outline.set_linewidth(0.55)
    for tick_label in colorbar.ax.get_yticklabels():
        tick_label.set_fontfamily(theme.font_family)


def _plot_hist(ax, x_values: list[Any], *, color: str, bins: int | str) -> None:
    values = _numeric_array(x_values, "x")
    ax.hist(values, bins=bins, color=color, alpha=0.88, edgecolor="#ffffff", linewidth=0.55)
    ax.set_ylabel("Count")
    _enforce_zero_baseline(ax)


def _plot_distribution(
    ax,
    kind: str,
    x_values: list[Any],
    y_values: list[Any],
    theme: Theme,
    *,
    highlight_label: Any | None = None,
    highlight_alpha: float = 1.0,
    muted_alpha: float = 0.5,
    show_points: bool = True,
) -> None:
    groups = list(dict.fromkeys(x_values))
    values_by_group = []
    for group in groups:
        values = [value for x_value, value in zip(x_values, y_values) if x_value == group]
        values_by_group.append(_numeric_array(values, "y"))
    positions = np.arange(1, len(groups) + 1)
    if kind == "box":
        result = ax.boxplot(values_by_group, positions=positions, patch_artist=True, widths=0.55, showfliers=False)
        for index, patch in enumerate(result["boxes"]):
            patch.set_facecolor(theme.categorical[index % len(theme.categorical)])
            patch.set_alpha(0.78 * _alpha_for_label(groups[index], highlight_label, highlight_alpha, muted_alpha))
            patch.set_edgecolor(theme.foreground)
        for key in ("medians", "whiskers", "caps"):
            for artist in result[key]:
                artist.set_color(theme.foreground)
                artist.set_linewidth(0.9)
    else:
        result = ax.violinplot(values_by_group, positions=positions, widths=0.72, showmeans=False, showmedians=True)
        for index, body in enumerate(result["bodies"]):
            body.set_facecolor(theme.categorical[index % len(theme.categorical)])
            body.set_alpha(0.72 * _alpha_for_label(groups[index], highlight_label, highlight_alpha, muted_alpha))
            body.set_edgecolor(theme.foreground)
            body.set_linewidth(0.6)
        for key in ("cmedians", "cmins", "cmaxes", "cbars"):
            if key in result:
                result[key].set_color(theme.foreground)
                result[key].set_linewidth(0.8)
    if show_points:
        _overlay_distribution_points(
            ax,
            positions,
            groups,
            values_by_group,
            theme,
            highlight_label=highlight_label,
            highlight_alpha=highlight_alpha,
            muted_alpha=muted_alpha,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels([str(group) for group in groups])
    _record_categorical_color_legend(
        ax,
        groups,
        theme,
        highlight_label=highlight_label,
        highlight_alpha=highlight_alpha,
        muted_alpha=muted_alpha,
    )


def _plot_raincloud(
    ax,
    x_values: list[Any],
    y_values: list[Any],
    theme: Theme,
    *,
    highlight_label: Any | None = None,
    highlight_alpha: float = 1.0,
    muted_alpha: float = 0.5,
    show_points: bool = True,
    point_size: float | None = None,
    point_alpha: float | None = None,
    max_points: int | None = None,
) -> None:
    groups = list(dict.fromkeys(x_values))
    values_by_group = []
    for group in groups:
        values = [value for x_value, value in zip(x_values, y_values) if x_value == group]
        values_by_group.append(_numeric_array(values, "y"))

    positions = np.arange(1, len(groups) + 1, dtype=float)
    marker_size = _validate_point_size(point_size, default=12.0)
    marker_alpha = _validate_point_alpha(point_alpha, default=0.66)
    for index, (group, values) in enumerate(zip(groups, values_by_group)):
        position = positions[index]
        color = theme.categorical[index % len(theme.categorical)]
        alpha = _alpha_for_label(group, highlight_label, highlight_alpha, muted_alpha)
        xs, density = _density_curve(values)
        if density.size and float(np.max(density)) > 0.0:
            scaled_density = density / float(np.max(density)) * 0.34
            baseline = position + 0.06
            cloud = ax.fill_between(
                xs,
                baseline,
                baseline + scaled_density,
                color=color,
                alpha=0.28 * alpha,
                linewidth=0.0,
                zorder=2.0,
            )
            cloud._tarchic_preserve_linewidth = True
            ax.plot(xs, baseline + scaled_density, color=color, alpha=max(0.72, 0.90 * alpha), linewidth=1.0, zorder=3.0)

        q1, median, q3 = np.percentile(values, [25, 50, 75])
        iqr = q3 - q1
        whisker_low = float(np.min(values[values >= q1 - 1.5 * iqr])) if iqr > 0 else float(np.min(values))
        whisker_high = float(np.max(values[values <= q3 + 1.5 * iqr])) if iqr > 0 else float(np.max(values))
        box_y = position - 0.15
        box_height = 0.105
        ax.hlines(box_y, whisker_low, whisker_high, color=theme.foreground, linewidth=0.75, alpha=0.78, zorder=3.2)
        ax.vlines([whisker_low, whisker_high], box_y - box_height * 0.34, box_y + box_height * 0.34, color=theme.foreground, linewidth=0.65, alpha=0.78, zorder=3.3)
        box = Rectangle(
            (q1, box_y - box_height / 2.0),
            max(float(q3 - q1), 1e-9),
            box_height,
            facecolor=color,
            edgecolor=theme.foreground,
            linewidth=0.75,
            alpha=0.70 * alpha,
            zorder=3.4,
        )
        ax.add_patch(box)
        ax.vlines(median, box_y - box_height / 2.0, box_y + box_height / 2.0, color=theme.foreground, linewidth=1.0, zorder=3.7)

        if show_points:
            point_values = _thin_1d_values(values, max_points)
            count = len(point_values)
            jitter = ((np.arange(count, dtype=float) * 0.61803398875) % 1.0 - 0.5) * 0.10
            ax.scatter(
                point_values,
                np.full(count, position - 0.31) + jitter,
                s=marker_size,
                color=color,
                edgecolor=theme.background,
                linewidth=0.30,
                alpha=min(marker_alpha, marker_alpha * alpha),
                zorder=4.0,
            )

    ax.set_yticks(positions)
    ax.set_yticklabels([str(group) for group in groups])
    ax.set_ylim(0.48, len(groups) + 0.56)
    _record_categorical_color_legend(
        ax,
        groups,
        theme,
        highlight_label=highlight_label,
        highlight_alpha=highlight_alpha,
        muted_alpha=muted_alpha,
    )


def _thin_1d_values(values: np.ndarray, max_points: int | None) -> np.ndarray:
    sample_limit = _validate_max_points(max_points)
    if sample_limit is None or len(values) <= sample_limit:
        return values
    return values[np.linspace(0, len(values) - 1, sample_limit, dtype=int)]


def _plot_heatmap(
    ax,
    x_values: list[Any],
    y_values: list[Any],
    z_values: list[Any] | None,
    theme: Theme,
    *,
    value_labels: bool,
    colorbar_label: str,
) -> None:
    if z_values is None:
        raise ValueError("kind='heatmap' requires z.")
    z_numeric = _numeric_array(z_values, "z")
    x_categories = list(dict.fromkeys(x_values))
    y_categories = list(dict.fromkeys(y_values))
    matrix = np.full((len(y_categories), len(x_categories)), np.nan)
    for x_value, y_value, z_value in zip(x_values, y_values, z_numeric):
        matrix[y_categories.index(y_value), x_categories.index(x_value)] = z_value
    cmap = LinearSegmentedColormap.from_list("tarchic_heat", theme.continuous)
    image = ax.imshow(matrix, cmap=cmap, aspect="auto")
    ax.set_xticks(np.arange(len(x_categories)))
    ax.set_xticklabels([str(value) for value in x_categories])
    ax.set_yticks(np.arange(len(y_categories)))
    ax.set_yticklabels([str(value) for value in y_categories])
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _style_colorbar(colorbar, theme, label=colorbar_label)
    if value_labels:
        _label_heatmap(ax, matrix, image=image, theme=theme)


def _plot_vector_field(
    ax,
    x_values: list[Any],
    y_values: list[Any],
    u_values: list[Any] | None,
    v_values: list[Any] | None,
    z_values: list[Any] | None,
    theme: Theme,
    *,
    metric: str | None,
    streamlines: bool,
    normalize: bool,
    max_points: int | None,
    colorbar_label: str | None,
    colorbar: bool = True,
    scalar_limits: tuple[float, float] | None = None,
) -> tuple[Any | None, str, bool]:
    if u_values is None:
        raise ValueError("kind='vector_field' requires u.")
    if v_values is None:
        raise ValueError("kind='vector_field' requires v.")
    x_numeric = _numeric_array(x_values, "x")
    y_numeric = _numeric_array(y_values, "y")
    u_numeric = _numeric_array(u_values, "u")
    v_numeric = _numeric_array(v_values, "v")
    if normalize:
        speed = np.hypot(u_numeric, v_numeric)
        nonzero = speed > 0
        u_numeric = np.divide(u_numeric, speed, out=np.zeros_like(u_numeric), where=nonzero)
        v_numeric = np.divide(v_numeric, speed, out=np.zeros_like(v_numeric), where=nonzero)

    scalar, scalar_label, signed = _vector_scalar_values(
        x_numeric,
        y_numeric,
        u_numeric,
        v_numeric,
        z_values,
        metric,
        colorbar_label=colorbar_label,
    )
    cmap = _vector_colormap(theme, signed=signed)
    norm = _scalar_norm(scalar, signed=signed, limits=scalar_limits)
    mappable = None
    if scalar is not None:
        contour_kwargs: dict[str, Any] = {"levels": 15, "cmap": cmap, "norm": norm, "alpha": 0.72, "zorder": 0}
        if norm is None and scalar_limits is not None:
            contour_kwargs["vmin"], contour_kwargs["vmax"] = scalar_limits
        mappable = ax.tricontourf(x_numeric, y_numeric, scalar, **contour_kwargs)
        if colorbar:
            colorbar_artist = ax.figure.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
            _style_colorbar(colorbar_artist, theme, label=scalar_label)

    if streamlines:
        x_grid, y_grid, u_grid, v_grid = _regular_vector_grid(x_numeric, y_numeric, u_numeric, v_numeric)
        ax.streamplot(
            x_grid,
            y_grid,
            u_grid,
            v_grid,
            color=theme.foreground,
            density=1.08,
            linewidth=0.72,
            arrowsize=0.72,
            minlength=0.08,
            zorder=2,
        )
    else:
        sample_limit = _validate_max_points(max_points) or min(len(x_numeric), 420)
        indices = np.linspace(0, len(x_numeric) - 1, sample_limit, dtype=int) if len(x_numeric) > sample_limit else np.arange(len(x_numeric))
        ax.quiver(
            x_numeric[indices],
            y_numeric[indices],
            u_numeric[indices],
            v_numeric[indices],
            angles="xy",
            scale_units="xy",
            scale=_vector_quiver_scale(u_numeric[indices], v_numeric[indices]),
            width=0.0038,
            headwidth=3.4,
            headlength=4.2,
            headaxislength=3.6,
            color=theme.foreground,
            alpha=0.78,
            zorder=2,
        )
    ax.set_aspect("equal", adjustable="box")
    ax.margins(0.035)
    return mappable, scalar_label, signed


def _vector_tile_payload(
    tile_label: Any,
    tile_values: list[Any],
    x_values: list[Any],
    y_values: list[Any],
    u_values: list[Any],
    v_values: list[Any],
    z_values: list[Any] | None,
) -> dict[str, np.ndarray | None]:
    mask = np.asarray([value == tile_label for value in tile_values], dtype=bool)
    payload = {
        "x": _numeric_array(np.asarray(x_values, dtype=object)[mask].tolist(), "x"),
        "y": _numeric_array(np.asarray(y_values, dtype=object)[mask].tolist(), "y"),
        "u": _numeric_array(np.asarray(u_values, dtype=object)[mask].tolist(), "u"),
        "v": _numeric_array(np.asarray(v_values, dtype=object)[mask].tolist(), "v"),
        "z": None,
    }
    if z_values is not None:
        payload["z"] = _numeric_array(np.asarray(z_values, dtype=object)[mask].tolist(), "z")
    return payload


def _equal_tile_axes(fig, row_count: int, column_count: int, *, reserve_colorbar: bool) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    fig_width, fig_height = fig.get_size_inches()
    left = 0.09
    right = 0.86 if reserve_colorbar else 0.96
    bottom = 0.12
    top = 0.90
    gap_inches = 0.22
    available_width = max((right - left) * fig_width, 0.1)
    available_height = max((top - bottom) * fig_height, 0.1)
    side_inches = min(
        (available_width - gap_inches * max(0, column_count - 1)) / column_count,
        (available_height - gap_inches * max(0, row_count - 1)) / row_count,
    )
    side_inches = max(side_inches, 0.25)
    side_width = side_inches / fig_width
    side_height = side_inches / fig_height
    gap_width = gap_inches / fig_width
    gap_height = gap_inches / fig_height
    total_width = column_count * side_width + max(0, column_count - 1) * gap_width
    total_height = row_count * side_height + max(0, row_count - 1) * gap_height
    x_start = left + max(0.0, (right - left - total_width) / 2.0)
    y_start = bottom + max(0.0, (top - bottom - total_height) / 2.0)
    axes = np.empty((row_count, column_count), dtype=object)
    for row_index in range(row_count):
        for column_index in range(column_count):
            x0 = x_start + column_index * (side_width + gap_width)
            y0 = y_start + (row_count - 1 - row_index) * (side_height + gap_height)
            axes[row_index, column_index] = fig.add_axes([x0, y0, side_width, side_height])
    colorbar_x = x_start + total_width + 0.018
    colorbar_box = (min(colorbar_x, 0.94), y_start, 0.018, total_height)
    return axes, colorbar_box


def _combined_scalar_limits(scalars: list[np.ndarray]) -> tuple[float, float]:
    values = np.concatenate([np.asarray(scalar, dtype=float).ravel() for scalar in scalars])
    low = float(np.min(values))
    high = float(np.max(values))
    if low == high:
        pad = max(abs(low) * 0.05, 1e-6)
        return low - pad, high + pad
    return low, high


def _set_shared_vector_limits(axes: np.ndarray, payloads: list[dict[str, Any]]) -> None:
    x_values = np.concatenate([payload["x"] for payload in payloads])
    y_values = np.concatenate([payload["y"] for payload in payloads])
    x_pad = max(float(np.ptp(x_values)) * 0.035, 1e-6)
    y_pad = max(float(np.ptp(y_values)) * 0.035, 1e-6)
    for ax in _visible_axes(axes):
        ax.set_xlim(float(np.min(x_values)) - x_pad, float(np.max(x_values)) + x_pad)
        ax.set_ylim(float(np.min(y_values)) - y_pad, float(np.max(y_values)) + y_pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_box_aspect(1)


def _validate_grid_columns(columns: int) -> int:
    if isinstance(columns, bool):
        raise ValueError("columns must be a positive integer.")
    try:
        value = int(columns)
    except (TypeError, ValueError) as exc:
        raise ValueError("columns must be a positive integer.") from exc
    if value <= 0 or value != columns:
        raise ValueError("columns must be a positive integer.")
    return value


def _vector_scalar_values(
    x_values: np.ndarray,
    y_values: np.ndarray,
    u_values: np.ndarray,
    v_values: np.ndarray,
    z_values: list[Any] | None,
    metric: str | None,
    *,
    colorbar_label: str | None,
) -> tuple[np.ndarray | None, str, bool]:
    metric_key = "z" if z_values is not None and metric is None else (metric or "magnitude")
    metric_key = metric_key.lower().strip().replace("-", "_")
    if metric_key in {"none", "clean", "arrows"}:
        return None, "", False
    if metric_key in {"z", "scalar", "background"}:
        if z_values is None:
            raise ValueError("vector_metric='z' requires z.")
        return _numeric_array(z_values, "z"), colorbar_label or "Scalar field", False
    if metric_key in {"magnitude", "speed", "norm"}:
        return np.hypot(u_values, v_values), "Vector magnitude", False
    if metric_key in {"energy", "kinetic_energy", "squared_magnitude"}:
        return u_values**2 + v_values**2, "Vector energy", False
    if metric_key in {"direction", "angle", "phase"}:
        return np.arctan2(v_values, u_values), "Vector direction", True
    if metric_key in {"divergence", "div"}:
        return _vector_grid_derivative_metric(x_values, y_values, u_values, v_values, "divergence"), "Divergence", True
    if metric_key in {"curl", "vorticity", "rotor"}:
        return _vector_grid_derivative_metric(x_values, y_values, u_values, v_values, "curl"), "Curl / vorticity", True
    if metric_key in {"compression", "convergence"}:
        return -_vector_grid_derivative_metric(x_values, y_values, u_values, v_values, "divergence"), "Compression", True
    raise ValueError(
        "vector_metric must be one of: magnitude, energy, direction, divergence, curl, "
        "compression, z, or none."
    )


def _vector_grid_derivative_metric(
    x_values: np.ndarray,
    y_values: np.ndarray,
    u_values: np.ndarray,
    v_values: np.ndarray,
    metric: str,
) -> np.ndarray:
    x_grid, y_grid, u_grid, v_grid = _regular_vector_grid(x_values, y_values, u_values, v_values)
    edge_order = 2 if min(u_grid.shape) >= 3 else 1
    du_dy, du_dx = np.gradient(u_grid, y_grid, x_grid, edge_order=edge_order)
    dv_dy, dv_dx = np.gradient(v_grid, y_grid, x_grid, edge_order=edge_order)
    metric_grid = du_dx + dv_dy if metric == "divergence" else dv_dx - du_dy
    return _grid_values_at_points(x_values, y_values, x_grid, y_grid, metric_grid)


def _regular_vector_grid(
    x_values: np.ndarray,
    y_values: np.ndarray,
    u_values: np.ndarray,
    v_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_grid = np.unique(x_values)
    y_grid = np.unique(y_values)
    if x_grid.size * y_grid.size != x_values.size:
        raise ValueError("divergence, curl, and stream vector plots require a complete rectangular x/y grid.")
    x_lookup = {value: index for index, value in enumerate(x_grid)}
    y_lookup = {value: index for index, value in enumerate(y_grid)}
    u_grid = np.full((y_grid.size, x_grid.size), np.nan)
    v_grid = np.full((y_grid.size, x_grid.size), np.nan)
    for x_value, y_value, u_value, v_value in zip(x_values, y_values, u_values, v_values):
        y_index = y_lookup[y_value]
        x_index = x_lookup[x_value]
        if np.isfinite(u_grid[y_index, x_index]) or np.isfinite(v_grid[y_index, x_index]):
            raise ValueError("divergence, curl, and stream vector plots require unique x/y grid coordinates.")
        u_grid[y_index, x_index] = u_value
        v_grid[y_index, x_index] = v_value
    if not np.all(np.isfinite(u_grid)) or not np.all(np.isfinite(v_grid)):
        raise ValueError("divergence, curl, and stream vector plots require a complete rectangular x/y grid.")
    return x_grid, y_grid, u_grid, v_grid


def _grid_values_at_points(
    x_values: np.ndarray,
    y_values: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    values_grid: np.ndarray,
) -> np.ndarray:
    x_lookup = {value: index for index, value in enumerate(x_grid)}
    y_lookup = {value: index for index, value in enumerate(y_grid)}
    return np.asarray([values_grid[y_lookup[y_value], x_lookup[x_value]] for x_value, y_value in zip(x_values, y_values)], dtype=float)


def _vector_colormap(theme: Theme, *, signed: bool) -> LinearSegmentedColormap:
    if signed:
        return LinearSegmentedColormap.from_list("tarchic_vector_signed", [theme.categorical[1], "#f8f8f8", theme.categorical[0]])
    return LinearSegmentedColormap.from_list("tarchic_vector", theme.continuous)


def _scalar_norm(values: np.ndarray | None, *, signed: bool, limits: tuple[float, float] | None) -> TwoSlopeNorm | None:
    if values is None:
        return None
    if not signed:
        return None
    low, high = limits if limits is not None else (float(np.min(values)), float(np.max(values)))
    if low < 0.0 < high:
        return TwoSlopeNorm(vmin=low, vcenter=0.0, vmax=high)
    return None


def _vector_quiver_scale(u_values: np.ndarray, v_values: np.ndarray) -> float:
    speed = np.hypot(u_values, v_values)
    median = float(np.median(speed[speed > 0])) if np.any(speed > 0) else 1.0
    return max(median * 18.0, 1e-6)


def _plot_correlation(ax, data: Any, x_key: Any, theme: Theme, *, value_labels: bool) -> None:
    if data is None or not isinstance(x_key, (list, tuple)):
        raise ValueError("kind='corr' requires data and x as a list of numeric column selectors.")
    columns = list(x_key)
    column_values = [_column(data, column, role=f"x[{column!r}]") for column in columns]
    _validate_lengths("corr", {str(column): values for column, values in zip(columns, column_values)})
    values = np.column_stack([_numeric_array(values, str(column)) for column, values in zip(columns, column_values)])
    finite_rows = np.all(np.isfinite(values), axis=1)
    if finite_rows.sum() < 2:
        raise ValueError("kind='corr' requires at least two complete finite rows.")
    corr = np.corrcoef(values[finite_rows], rowvar=False)
    cmap = LinearSegmentedColormap.from_list("tarchic_corr", [theme.categorical[0], "#f8f8f8", theme.categorical[1]])
    image = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1, aspect="equal")
    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels([str(column) for column in columns], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(columns)))
    ax.set_yticklabels([str(column) for column in columns])
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _style_colorbar(colorbar, theme, label="Pearson r")
    if value_labels:
        _label_heatmap(ax, corr, fmt="{:.2f}", image=image, theme=theme)


def _plot_stacked_bars(
    ax,
    x_values: list[Any],
    y_values: list[Any],
    hue_values: list[Any] | None,
    colors: list[str],
    *,
    value_labels: bool,
    annotation_bar: bool = False,
    highlight_label: Any | None = None,
    highlight_alpha: float = 1.0,
    muted_alpha: float = 0.5,
) -> None:
    if hue_values is None:
        raise ValueError("kind='stacked_bar' requires hue.")
    categories = list(dict.fromkeys(x_values))
    groups = list(dict.fromkeys(hue_values))
    positions = np.arange(len(categories), dtype=float)
    positive_bottom = np.zeros(len(categories))
    negative_bottom = np.zeros(len(categories))
    for group_index, group in enumerate(groups):
        alpha = _alpha_for_label(group, highlight_label, highlight_alpha, muted_alpha)
        values = np.array(
            [
                sum(float(value) for x_value, hue_value, value in zip(x_values, hue_values, y_values) if x_value == category and hue_value == group)
                for category in categories
            ],
            dtype=float,
        )
        _numeric_array(values, "y")
        bottoms = np.where(values >= 0, positive_bottom, negative_bottom)
        bars = ax.bar(
            positions,
            values,
            bottom=bottoms,
            color=colors[group_index % len(colors)],
            label=str(group),
            width=0.72,
            alpha=alpha,
        )
        if value_labels:
            texts = ax.bar_label(bars, fmt="%.2f", label_type="center", fontsize=7)
            _apply_bar_label_contrast(ax, bars, texts)
        positive_bottom += np.where(values >= 0, values, 0.0)
        negative_bottom += np.where(values < 0, values, 0.0)
    if annotation_bar:
        _annotate_stacked_bar_totals(ax, positions, positive_bottom, negative_bottom)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(category) for category in categories])
    _enforce_zero_baseline(ax)


def _add_reference_line(
    ax,
    value: float,
    *,
    label: str | bool | None = None,
    style: Mapping[str, Any] | None = None,
    orientation: str = "horizontal",
    default_label: str | None = None,
):
    style = dict(style or {})
    style_label = style.pop("label", None)
    resolved_label = _reference_legend_label(value, label=label, style_label=style_label, default_label=default_label)
    kwargs = {
        "color": "#555b64",
        "linewidth": 0.9,
        "linestyle": (0, (5, 4)),
        **style,
    }
    if resolved_label is not None:
        kwargs["label"] = resolved_label
    if orientation == "vertical":
        line = ax.axvline(value, **kwargs)
    else:
        line = ax.axhline(value, **kwargs)
    line._tarchic_preserve_linewidth = True
    return line


def _annotate_stacked_bar_totals(ax, positions: np.ndarray, positive_totals: np.ndarray, negative_totals: np.ndarray) -> None:
    for position, positive_total, negative_total in zip(positions, positive_totals, negative_totals):
        if positive_total:
            ax.annotate(
                f"{positive_total:.2f}",
                xy=(position, positive_total),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        if negative_total:
            ax.annotate(
                f"{negative_total:.2f}",
                xy=(position, negative_total),
                xytext=(0, -2),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=7,
            )


def _reference_legend_label(
    value: float,
    *,
    label: str | bool | None,
    style_label: Any,
    default_label: str | None,
) -> str | None:
    if label is False or style_label is False:
        return None
    if label is not None and label is not True:
        return str(label)
    if style_label is not None and style_label is not True:
        return str(style_label)
    return default_label if default_label is not None else f"Reference = {value:g}"


def _plot_waterfall(
    ax,
    x_values: list[Any],
    y_values: list[Any],
    theme: Theme,
    *,
    value_labels: bool,
    reference: float | None,
    reference_label: str | bool | None,
    reference_style: Mapping[str, Any] | None,
) -> None:
    deltas = _numeric_array(y_values, "y")
    starts = np.r_[0.0, np.cumsum(deltas)[:-1]]
    positions = np.arange(len(deltas))
    colors = [theme.categorical[0] if value >= 0 else theme.categorical[1] for value in deltas]
    bars = ax.bar(positions, deltas, bottom=starts, color=colors, width=0.68)
    if np.any(deltas >= 0):
        _record_axis_legend_item(
            ax,
            Patch(facecolor=theme.categorical[0], edgecolor=theme.foreground, linewidth=0.65, alpha=0.92),
            "Positive delta",
        )
    if np.any(deltas < 0):
        _record_axis_legend_item(
            ax,
            Patch(facecolor=theme.categorical[1], edgecolor=theme.foreground, linewidth=0.65, alpha=0.92),
            "Negative delta",
        )
    ax.plot(positions, starts + deltas, color=theme.foreground, linewidth=0.85, marker="o", markersize=2.8)
    ax.axhline(0, color=theme.foreground, linewidth=0.8)
    if reference is not None:
        _add_reference_line(ax, reference, label=reference_label, style=reference_style)
    if value_labels:
        ax.bar_label(bars, labels=[f"{value:+.2f}" for value in deltas], padding=2, fontsize=7, color=theme.foreground)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(value) for value in x_values])
    _enforce_zero_baseline(ax)


def _label_heatmap(ax, matrix: np.ndarray, *, fmt: str = "{:.2f}", image, theme: Theme) -> None:
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            if np.isfinite(value):
                background = image.cmap(image.norm(value))
                text_color = contrast_text_color(background, page_background=theme.background)
                text = ax.text(column, row, fmt.format(value), ha="center", va="center", fontsize=7, color=text_color)
                text._tarchic_background_color = background


def _apply_bar_label_contrast(ax, bars, texts) -> None:
    for bar, text in zip(bars, texts):
        text.set_color(_contrast_text_color_for_patch(ax, bar))


def _contrast_text_color_for_patch(ax, patch) -> str:
    return contrast_text_color(patch.get_facecolor(), page_background=ax.get_facecolor())


def _direct_label_series(ax, x_values: list[Any], y_values: list[Any], label: str, color: str, alpha: float, theme: Theme) -> None:
    if not x_values or not y_values:
        return
    ax.annotate(
        label,
        xy=(x_values[-1], y_values[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        color=color,
        alpha=max(alpha, 0.72),
        fontsize=theme.legend_size_pt,
        fontfamily=theme.font_family,
        fontweight="semibold" if alpha >= 1.0 else "normal",
        clip_on=False,
    )


def _overlay_distribution_points(
    ax,
    positions: np.ndarray,
    groups: list[Any],
    values_by_group: list[np.ndarray],
    theme: Theme,
    *,
    highlight_label: Any | None,
    highlight_alpha: float,
    muted_alpha: float,
) -> None:
    for index, values in enumerate(values_by_group):
        count = len(values)
        if count == 0:
            continue
        jitter = ((np.arange(count, dtype=float) * 0.61803398875) % 1.0 - 0.5) * 0.18
        alpha = min(0.72, 0.60 * _alpha_for_label(groups[index], highlight_label, highlight_alpha, muted_alpha))
        ax.scatter(
            np.full(count, positions[index]) + jitter,
            values,
            s=14,
            color=theme.categorical[index % len(theme.categorical)],
            edgecolor=theme.background,
            linewidth=0.35,
            alpha=alpha,
            zorder=3.5,
        )


def _style_matrix_axes(ax, theme: Theme) -> None:
    if not ax.images:
        return
    matrix = ax.images[0].get_array()
    row_count, column_count = matrix.shape[:2]
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, column_count, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, row_count, 1), minor=True)
    ax.grid(which="minor", color=theme.background, linewidth=0.8, linestyle="-")
    ax.tick_params(which="minor", bottom=False, left=False)


def _add_bar_shadows(ax, bars, *, horizontal: bool) -> None:
    for bar in bars:
        if horizontal:
            ax.barh(
                bar.get_y() + bar.get_height() / 2 - 0.01,
                bar.get_width(),
                left=bar.get_x() + 0.015,
                height=bar.get_height(),
                color="#000000",
                alpha=0.10,
                zorder=max(0, bar.get_zorder() - 1),
            )
        else:
            ax.bar(
                bar.get_x() + bar.get_width() / 2 + 0.015,
                bar.get_height(),
                bottom=bar.get_y() - 0.01,
                width=bar.get_width(),
                color="#000000",
                alpha=0.10,
                zorder=max(0, bar.get_zorder() - 1),
            )


def _add_bar_line(ax, bars, *, color: str, horizontal: bool) -> None:
    if horizontal:
        x_points = [bar.get_width() for bar in bars]
        y_points = [bar.get_y() + bar.get_height() / 2 for bar in bars]
    else:
        x_points = [bar.get_x() + bar.get_width() / 2 for bar in bars]
        y_points = [bar.get_height() for bar in bars]
    ax.plot(x_points, y_points, color=color, linewidth=0.9, marker="o", markersize=2.6, zorder=4)


def _apply_bar_hatches(bars, patterns: list[str]) -> None:
    for bar, pattern in zip(bars, patterns):
        if not pattern:
            continue
        bar.set_hatch(pattern)
        bar.set_edgecolor("#24272c")
        bar.set_linewidth(max(float(bar.get_linewidth()), 0.55))


def _resolve_hatches(
    hatch: bool | str | list[str] | tuple[str, ...] | dict[Any, str] | None,
    count: int,
    *,
    labels: list[Any] | None = None,
) -> list[str]:
    if hatch is None or hatch is False:
        return [""] * count
    if hatch is True:
        base = ["", "///", "\\\\\\", "...", "xx", "++", "--"]
        return [base[index % len(base)] for index in range(count)]
    if isinstance(hatch, str):
        return [hatch] * count
    if isinstance(hatch, dict):
        label_values = labels or list(range(count))
        return [str(hatch.get(label, "")) for label in label_values]
    patterns = [str(pattern) for pattern in hatch]
    if not patterns:
        return [""] * count
    return [patterns[index % len(patterns)] for index in range(count)]


def _decoration_options(decoration: str | list[str] | tuple[str, ...] | None) -> set[str]:
    if decoration is None:
        return set()
    if isinstance(decoration, str):
        decoration = [decoration]
    return {str(option).lower().strip() for option in decoration}


def _has_non_numeric(values: list[Any]) -> bool:
    for value in values:
        try:
            float(value)
        except (TypeError, ValueError):
            return True
    return False


def _format_table_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, np.floating):
        return f"{float(value):.2f}"
    return str(value)


def _numeric_array(values: list[Any] | tuple[Any, ...] | np.ndarray, name: str) -> np.ndarray:
    try:
        numeric = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric for this chart kind.") from exc
    if numeric.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(numeric)):
        raise ValueError(f"{name} contains non-finite values.")
    return numeric


def _require_y(y: Any, kind: str) -> None:
    if y is None:
        raise ValueError(f"kind={kind!r} requires y.")


def _require_y2(y2: Any, kind: str) -> None:
    if y2 is None:
        raise ValueError(f"kind={kind!r} requires y2.")


def _require_z(z: Any, kind: str) -> None:
    if z is None:
        raise ValueError(f"kind={kind!r} requires z.")


def _require_u(u: Any, kind: str) -> None:
    if u is None:
        raise ValueError(f"kind={kind!r} requires u.")


def _require_v(v: Any, kind: str) -> None:
    if v is None:
        raise ValueError(f"kind={kind!r} requires v.")


def _require_hue(hue: Any, kind: str) -> None:
    if hue is None:
        raise ValueError(f"kind={kind!r} requires hue.")


def _uses_zero_baseline(kind: str, requested: bool | None) -> bool:
    if requested is not None:
        return requested
    return kind in {"bar", "barh", "lollipop", "area"}


def _alpha_for_label(label: Any, highlight_label: Any | None, highlight_alpha: float, muted_alpha: float) -> float:
    if highlight_label is None:
        return 1.0
    return highlight_alpha if str(label) == str(highlight_label) else muted_alpha


def _enforce_zero_baseline(ax, *, horizontal: bool = False) -> None:
    if horizontal:
        low, high = ax.get_xlim()
        ax.set_xlim(min(low, 0.0), max(high, 0.0))
    else:
        low, high = ax.get_ylim()
        ax.set_ylim(min(low, 0.0), max(high, 0.0))


def _group_xy(x_values: list[Any], y_values: list[Any], hue_values: list[Any]) -> list[tuple[Any, list[Any], list[Any]]]:
    groups: dict[Any, tuple[list[Any], list[Any]]] = {}
    for x_value, y_value, hue_value in zip(x_values, y_values, hue_values):
        group_x, group_y = groups.setdefault(hue_value, ([], []))
        group_x.append(x_value)
        group_y.append(y_value)
    return [(label, values[0], values[1]) for label, values in groups.items()]


def _group_xy_with_extras(
    x_values: list[Any],
    y_values: list[Any],
    hue_values: list[Any],
    extras: Mapping[str, list[Any] | None],
) -> list[tuple[Any, list[Any], list[Any], dict[str, list[Any]]]]:
    active_extras = {name: values for name, values in extras.items() if values is not None}
    groups: dict[Any, dict[str, Any]] = {}
    for index, (x_value, y_value, hue_value) in enumerate(zip(x_values, y_values, hue_values)):
        group = groups.setdefault(
            hue_value,
            {"x": [], "y": [], "extras": {name: [] for name in active_extras}},
        )
        group["x"].append(x_value)
        group["y"].append(y_value)
        for name, values in active_extras.items():
            group["extras"][name].append(values[index])
    return [(label, group["x"], group["y"], group["extras"]) for label, group in groups.items()]


def _column(data: Any, key: Any, *, role: str = "value") -> list[Any]:
    if key is None:
        return []

    if data is None:
        if isinstance(key, str):
            raise ValueError(f"{role}={key!r} looks like a column name, but no data was provided.")
        return _coerce_vector(key, role=role, selector_hint=False)

    found, values = _extract_column(data, key)
    if found:
        return _coerce_vector(values, role=role, selector_hint=True)
    if _is_direct_vector(key):
        return _coerce_vector(key, role=role, selector_hint=False)
    raise ValueError(_missing_column_message(data, key, role))


def _has_column(data: Any, key: Any) -> bool:
    if data is None:
        return False
    found, _values = _extract_column(data, key)
    return found


def _label_from_key(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, (int, np.integer)):
        return str(int(key))
    return ""


def _pca_projection(
    data: Any,
    feature_spec: Any,
    *,
    hue: Any | None,
    n_components: int | None,
    display_components: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    matrix, feature_names = _feature_matrix(data, feature_spec, exclude=hue)
    requested_components = _validate_pca_components(
        n_components,
        display_components=display_components,
        max_components=min(matrix.shape),
    )
    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    total_variance = float(np.sum(centered**2))
    if total_variance <= 0:
        raise ValueError("PCA projection requires at least one feature with non-zero variance.")

    _u, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    scores = centered @ vt[:requested_components].T
    explained = singular_values**2
    explained_ratio = explained / float(np.sum(explained))
    pca_info = {
        "n_components": requested_components,
        "display_components": display_components,
        "n_samples": int(matrix.shape[0]),
        "n_features": int(matrix.shape[1]),
        "feature_names": tuple(feature_names),
        "components": vt[:requested_components].copy(),
        "explained_variance_ratio": explained_ratio[:requested_components].copy(),
        "displayed_variance_ratio": float(np.sum(explained_ratio[:display_components])),
        "retained_variance_ratio": float(np.sum(explained_ratio[:requested_components])),
    }
    return scores[:, :display_components], pca_info


def _validate_pca_components(n_components: int | None, *, display_components: int, max_components: int) -> int:
    requested = display_components if n_components is None else n_components
    if isinstance(requested, bool):
        raise ValueError("pca_components must be an integer, not a boolean.")
    try:
        requested_int = int(requested)
    except (TypeError, ValueError) as exc:
        raise ValueError("pca_components must be an integer.") from exc
    if requested_int != requested:
        raise ValueError("pca_components must be an integer.")
    if requested_int < display_components:
        raise ValueError(
            f"pca_components={requested_int} cannot be shown with this chart; "
            f"use at least {display_components} components or switch chart kind."
        )
    if requested_int > max_components:
        raise ValueError(
            f"pca_components={requested_int} exceeds the PCA limit {max_components}; "
            "the limit is min(n_samples, n_features)."
        )
    return requested_int


def _feature_matrix(data: Any, feature_spec: Any, *, exclude: Any | None) -> tuple[np.ndarray, list[str]]:
    if feature_spec is None:
        return _infer_feature_matrix(data, exclude=exclude)
    if data is not None and _is_feature_selector_sequence(feature_spec):
        selectors = list(feature_spec)
        if not selectors:
            raise ValueError("features must include at least two feature columns for PCA.")
        columns = [_column(data, selector, role=f"features[{selector!r}]") for selector in selectors]
        _validate_lengths("PCA features", {str(selector): values for selector, values in zip(selectors, columns)})
        matrix = np.column_stack([_numeric_array(values, f"features[{selector!r}]") for selector, values in zip(selectors, columns)])
        return _validate_feature_matrix(matrix, role="features"), [str(selector) for selector in selectors]
    if data is not None and isinstance(feature_spec, (str, int, np.integer)):
        values = _column(data, feature_spec, role="features")
        return _validate_feature_matrix(values, role="features"), [_label_from_key(feature_spec)]
    return _validate_feature_matrix(feature_spec, role="features"), _feature_matrix_labels(feature_spec)


def _infer_feature_matrix(data: Any, *, exclude: Any | None) -> tuple[np.ndarray, list[str]]:
    if data is None:
        raise ValueError("PCA projection requires high-dimensional data through data=, features=, or x=<2D matrix>.")

    columns = _available_columns(data)
    if columns:
        feature_values = []
        feature_names = []
        for column in columns:
            if exclude is not None and column == exclude:
                continue
            try:
                values = _column(data, column, role=f"features[{column!r}]")
                numeric = np.asarray(values, dtype=float)
            except (TypeError, ValueError):
                continue
            if numeric.ndim != 1 or numeric.size == 0 or not np.all(np.isfinite(numeric)):
                continue
            feature_values.append(numeric)
            feature_names.append(str(column))
        if len(feature_values) < 2:
            raise ValueError(
                "PCA feature inference found fewer than two finite numeric columns; "
                "pass features=[...] explicitly."
            )
        _validate_lengths("PCA features", {name: values for name, values in zip(feature_names, feature_values)})
        return _validate_feature_matrix(np.column_stack(feature_values), role="features"), feature_names

    return _validate_feature_matrix(data, role="data"), _feature_matrix_labels(data)


def _validate_feature_matrix(values: Any, *, role: str) -> np.ndarray:
    if hasattr(values, "to_numpy"):
        values = values.to_numpy()
    try:
        matrix = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{role} must resolve to a 2D numeric matrix for PCA projection.") from exc
    if matrix.ndim != 2:
        raise ValueError(f"{role} must resolve to a 2D numeric matrix for PCA projection; got shape {matrix.shape}.")
    if matrix.shape[0] < 2:
        raise ValueError("PCA projection requires at least two rows.")
    if matrix.shape[1] < 2:
        raise ValueError("PCA projection requires at least two feature columns.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("PCA features contain non-finite values.")
    return matrix


def _is_feature_selector_sequence(value: Any) -> bool:
    if isinstance(value, (str, bytes, Mapping)):
        return False
    try:
        values = list(value)
    except TypeError:
        return False
    return all(isinstance(item, (str, int, np.integer)) for item in values)


def _feature_matrix_labels(values: Any) -> list[str]:
    try:
        columns = getattr(values, "columns", None)
        if columns is not None:
            return [str(column) for column in columns]
    except TypeError:
        pass
    try:
        count = int(np.asarray(values).shape[1])
    except (IndexError, TypeError, ValueError):
        count = 0
    return [f"feature_{index + 1}" for index in range(count)]


def _pca_axis_label(pca_info: dict[str, Any] | None, index: int) -> str:
    if pca_info is None:
        return ""
    ratios = pca_info["explained_variance_ratio"]
    if index >= len(ratios):
        return f"PC{index + 1}"
    return f"PC{index + 1} ({float(ratios[index]) * 100:.1f}%)"


def _pca_note(pca_info: dict[str, Any], *, display_components: int) -> str:
    return (
        f"PCA projected {pca_info['n_features']} features to {pca_info['n_components']} components; "
        f"the plotted PC1-PC{display_components} axes explain {pca_info['displayed_variance_ratio'] * 100:.1f}% "
        f"of variance."
    )


def _extract_column(data: Any, key: Any) -> tuple[bool, Any]:
    if isinstance(data, Mapping):
        try:
            return (True, data[key]) if key in data else (False, None)
        except TypeError:
            return False, None

    dtype = getattr(data, "dtype", None)
    names = getattr(dtype, "names", None)
    if names is not None and key in names:
        return True, data[key]

    if _is_record_sequence(data) and not isinstance(key, (list, tuple, np.ndarray)):
        rows = list(data)
        if rows and key in rows[0]:
            return True, [row[key] for row in rows]
        return False, None

    columns = getattr(data, "columns", None)
    if columns is not None:
        try:
            if key in columns:
                return True, data[key]
        except TypeError:
            pass
        if isinstance(key, (int, np.integer)):
            iloc = getattr(data, "iloc", None)
            if iloc is not None:
                try:
                    return True, iloc[:, int(key)]
                except (IndexError, KeyError, TypeError, ValueError):
                    return False, None

    column_names = getattr(data, "column_names", None)
    if column_names is not None:
        try:
            if key in column_names:
                column = getattr(data, "column", None)
                return True, column(key) if callable(column) else data[key]
        except (KeyError, IndexError, TypeError, ValueError):
            return False, None

    if isinstance(key, str):
        try:
            return True, data[key]
        except (KeyError, IndexError, TypeError, ValueError):
            return False, None

    if isinstance(key, (int, np.integer)):
        return _extract_positional_column(data, int(key))

    return False, None


def _extract_positional_column(data: Any, index: int) -> tuple[bool, Any]:
    try:
        array = np.asarray(data)
    except (TypeError, ValueError):
        array = None
    if array is not None and array.ndim == 2:
        try:
            return True, array[:, index]
        except IndexError:
            return False, None

    if isinstance(data, (list, tuple)) and data and not isinstance(data[0], Mapping):
        try:
            return True, [row[index] for row in data]
        except (IndexError, TypeError):
            return False, None

    try:
        return True, data[index]
    except (KeyError, IndexError, TypeError, ValueError):
        return False, None


def _coerce_vector(values: Any, *, role: str, selector_hint: bool) -> list[Any]:
    if isinstance(values, (str, bytes)):
        hint = " as data='...'" if selector_hint else " as a sequence such as ['...']"
        raise ValueError(f"{role} must resolve to a 1D sequence; got a string scalar{hint}.")

    if hasattr(values, "to_pylist"):
        values = values.to_pylist()
    if hasattr(values, "to_numpy"):
        values = values.to_numpy()

    if isinstance(values, np.ndarray):
        array = values
    else:
        try:
            values = list(values)
        except TypeError as exc:
            raise ValueError(f"{role} must be a column selector or a 1D sequence.") from exc
        try:
            array = np.asarray(values)
        except (TypeError, ValueError):
            array = np.asarray(values, dtype=object)

    if array.ndim == 0:
        raise ValueError(f"{role} resolved to a scalar; pass a column selector or a 1D sequence.")
    if array.ndim == 2 and 1 in array.shape:
        warnings.warn(f"{role} resolved to a 2D vector with shape {array.shape}; flattening to 1D.", UserWarning, stacklevel=3)
        array = array.reshape(-1)
    elif array.ndim != 1:
        raise ValueError(f"{role} must resolve to a 1D sequence; got shape {array.shape}. For 2D arrays, pass a column index such as {role}=0.")

    result = array.tolist()
    if len(result) == 0:
        raise ValueError(f"{role} must not be empty.")
    return result


def _is_direct_vector(value: Any) -> bool:
    if isinstance(value, (str, bytes, Mapping)):
        return False
    try:
        iter(value)
    except TypeError:
        return False
    return True


def _is_record_sequence(data: Any) -> bool:
    return isinstance(data, (list, tuple)) and bool(data) and all(isinstance(row, Mapping) for row in data)


def _validate_lengths(kind: str, series: dict[str, list[Any] | np.ndarray | None]) -> None:
    lengths = {name: len(values) for name, values in series.items() if values is not None}
    if len(lengths) <= 1:
        return
    expected = next(iter(lengths.values()))
    if all(length == expected for length in lengths.values()):
        return
    details = ", ".join(f"{name}={length}" for name, length in lengths.items())
    raise ValueError(f"Input lengths must match for kind={kind!r}; got {details}.")


def _missing_column_message(data: Any, key: Any, role: str) -> str:
    message = f"{role}={key!r} was not found in data."
    available = _available_columns(data)
    if available:
        shown = ", ".join(repr(value) for value in available[:12])
        suffix = ", ..." if len(available) > 12 else ""
        message += f" Available columns: {shown}{suffix}."
    elif _array_column_count(data) is not None:
        count = _array_column_count(data)
        message += f" Data looks like a 2D array; use a positional column index from 0 to {count - 1}."
    return message


def _available_columns(data: Any) -> list[Any]:
    if isinstance(data, Mapping):
        return list(data.keys())
    dtype = getattr(data, "dtype", None)
    names = getattr(dtype, "names", None)
    if names is not None:
        return list(names)
    columns = getattr(data, "columns", None)
    if columns is not None:
        try:
            return list(columns)
        except TypeError:
            return []
    column_names = getattr(data, "column_names", None)
    if column_names is not None:
        try:
            return list(column_names)
        except TypeError:
            return []
    if _is_record_sequence(data):
        keys: list[Any] = []
        for row in data:
            for key in row:
                if key not in keys:
                    keys.append(key)
        return keys
    count = _array_column_count(data)
    return list(range(count)) if count is not None else []


def _array_column_count(data: Any) -> int | None:
    try:
        array = np.asarray(data)
    except (TypeError, ValueError):
        return None
    if array.ndim == 2:
        return int(array.shape[1])
    return None
