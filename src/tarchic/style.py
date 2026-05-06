"""Matplotlib styling for camera-ready figures."""

from __future__ import annotations

from cycler import cycler

from .theme import Theme, load_theme
from .venues import get_venue


_LEGEND_X_AXIS_GAP_PT = 1.25
_FIGURE_EDGE_PAD_PX = 8.0
_MAX_LEGEND_COLUMNS = 5
_MAX_LEGEND_BOTTOM = 0.82
_X_TICK_LABEL_GAP_PT = 3.0
_X_TICK_LABEL_FIT_FRACTION = 0.92
_X_TICK_SMALL_EXPANSION = 1.18
_X_TICK_MAX_EXPANSION = 2.15
_X_TICK_MIN_EXPANDED_ASPECT = 0.34
_ROTATED_X_TICK_AXIS_GAP_PT = 1.0
_Y_TICK_ROTATE_WIDTH_FRACTION = 0.30
_Y_TICK_MAX_LEFT = 0.42
_Y_TICK_EXPAND_PAD_FRACTION = 0.012
_ROTATED_Y_TICK_AXIS_GAP_PT = 1.0
_ROTATED_Y_TICK_LABEL_GAP_PT = 2.0


def set_theme_cycle(ax, theme: Theme) -> None:
    ax.set_prop_cycle(cycler(color=theme.categorical))


def apply_camera_ready_style(
    ax,
    *,
    theme: Theme | str | None = None,
    venue: str = "neurips26",
    title: str | bool | None = None,
    legend: bool = True,
) -> None:
    resolved_theme = load_theme(theme)
    venue_spec = get_venue(venue)
    figure = ax.figure

    figure.set_dpi(max(figure.dpi, 144))
    figure.patch.set_facecolor(resolved_theme.background)
    ax.set_facecolor(resolved_theme.background)
    ax.set_axisbelow(True)

    ax.grid(
        True,
        color=resolved_theme.grid_color,
        alpha=resolved_theme.grid_alpha,
        linewidth=resolved_theme.grid_linewidth_pt,
        linestyle=_grid_linestyle(resolved_theme.grid_linestyle),
    )
    ax.minorticks_on()
    ax.grid(
        True,
        which="minor",
        color=resolved_theme.grid_color,
        alpha=0.24,
        linewidth=0.35,
        linestyle=(0, (1.0, 4.0)),
    )
    for gridline in [*ax.get_xgridlines(), *ax.get_ygridlines()]:
        gridline.set_dash_capstyle("round")

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(resolved_theme.foreground)
        ax.spines[side].set_linewidth(resolved_theme.spine_linewidth_pt)
        ax.spines[side].set_position(("outward", resolved_theme.spine_offset_pt))

    ax.tick_params(
        axis="both",
        colors=resolved_theme.foreground,
        labelsize=resolved_theme.tick_label_size_pt,
        width=resolved_theme.spine_linewidth_pt,
        length=3.0,
    )
    ax.xaxis.label.set_size(resolved_theme.axis_label_size_pt)
    ax.yaxis.label.set_size(resolved_theme.axis_label_size_pt)
    ax.xaxis.label.set_color(resolved_theme.foreground)
    ax.yaxis.label.set_color(resolved_theme.foreground)
    ax.xaxis.label.set_fontfamily(resolved_theme.font_family)
    ax.yaxis.label.set_fontfamily(resolved_theme.font_family)
    ax.xaxis.label.set_fontweight("semibold")
    ax.yaxis.label.set_fontweight("semibold")
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick_label.set_fontfamily(resolved_theme.font_family)

    if title is None:
        title = resolved_theme.titles
    if title is False:
        ax.set_title("")
    elif isinstance(title, str):
        ax.set_title(
            title,
            fontsize=resolved_theme.title_size_pt,
            color=resolved_theme.foreground,
            pad=7,
            fontfamily=resolved_theme.font_family,
            fontweight="semibold",
        )

    try:
        ax.margins(x=resolved_theme.data_margin, y=resolved_theme.data_margin)
    except TypeError:
        pass

    _style_artists(ax, resolved_theme, venue_spec.min_line_width_pt)
    legend_artist = None
    if legend:
        legend_artist = _move_legend_bottom(ax, resolved_theme)
    _apply_layout_grid(ax, legend_artist, venue_spec)


def apply_dual_axis_style(
    ax,
    secondary_ax,
    *,
    theme: Theme | str | None = None,
    venue: str = "neurips26",
    title: str | bool | None = None,
    legend: bool = True,
) -> None:
    resolved_theme = load_theme(theme)
    venue_spec = get_venue(venue)

    apply_camera_ready_style(ax, theme=resolved_theme, venue=venue, title=title, legend=False)

    secondary_ax.set_facecolor("none")
    secondary_ax.grid(False)
    secondary_ax.tick_params(
        axis="y",
        colors=resolved_theme.foreground,
        labelsize=resolved_theme.tick_label_size_pt,
        width=resolved_theme.spine_linewidth_pt,
        length=3.0,
    )
    secondary_ax.yaxis.label.set_size(resolved_theme.axis_label_size_pt)
    secondary_ax.yaxis.label.set_color(resolved_theme.foreground)
    secondary_ax.yaxis.label.set_fontfamily(resolved_theme.font_family)
    secondary_ax.yaxis.label.set_fontweight("semibold")
    for tick_label in secondary_ax.get_yticklabels():
        tick_label.set_fontfamily(resolved_theme.font_family)
    secondary_ax.spines["top"].set_visible(False)
    secondary_ax.spines["left"].set_visible(False)
    secondary_ax.spines["bottom"].set_visible(False)
    secondary_ax.spines["right"].set_visible(True)
    secondary_ax.spines["right"].set_color(resolved_theme.foreground)
    secondary_ax.spines["right"].set_linewidth(resolved_theme.spine_linewidth_pt)
    secondary_ax.spines["right"].set_position(("outward", resolved_theme.spine_offset_pt))
    _style_artists(secondary_ax, resolved_theme, venue_spec.min_line_width_pt)

    legend_artist = None
    if legend:
        handles, labels = _combined_legend_handles(ax, secondary_ax)
        if handles:
            legend_artist = _create_bottom_legend(
                ax,
                handles,
                labels,
                resolved_theme,
                ncol=min(len(labels), _MAX_LEGEND_COLUMNS),
            )
    _apply_layout_grid(ax, legend_artist, venue_spec)


def _style_artists(ax, theme: Theme, min_line_width_pt: float) -> None:
    for line in ax.lines:
        if not getattr(line, "_tarchic_preserve_linewidth", False):
            line.set_linewidth(max(theme.line_width_pt, min_line_width_pt))
        line.set_solid_capstyle("round")
        line.set_solid_joinstyle("round")
        if line.get_marker() not in {"None", "", None}:
            line.set_markersize(theme.marker_size_pt)
            line.set_markeredgecolor(theme.background)
            line.set_markeredgewidth(0.45)
    for collection in ax.collections:
        if getattr(collection, "_tarchic_preserve_linewidth", False):
            continue
        try:
            collection.set_linewidth(max(theme.spine_linewidth_pt, min_line_width_pt))
        except TypeError:
            pass
    for patch in ax.patches:
        if getattr(patch, "_tarchic_preserve_linewidth", False):
            continue
        patch.set_linewidth(max(theme.spine_linewidth_pt, min_line_width_pt))


def _combined_legend_handles(*axes):
    combined = []
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        combined.extend((handle, label) for handle, label in zip(handles, labels) if label and not label.startswith("_"))
        combined.extend(_extra_legend_items(axis))
    filtered = _dedupe_legend_items(combined)
    if not filtered:
        return (), ()
    handles, labels = zip(*filtered)
    return handles, labels


def _move_legend_bottom(ax, theme: Theme):
    handles, labels = ax.get_legend_handles_labels()
    filtered = [(handle, label) for handle, label in zip(handles, labels) if label and not label.startswith("_")]
    filtered.extend(_extra_legend_items(ax))
    filtered = _dedupe_legend_items(filtered)
    if not filtered:
        return None
    handles, labels = zip(*filtered)
    return _create_bottom_legend(ax, handles, labels, theme, ncol=min(len(labels), _MAX_LEGEND_COLUMNS))


def _extra_legend_items(ax):
    return [
        (handle, label)
        for handle, label in getattr(ax, "_tarchic_legend_items", ())
        if label and not str(label).startswith("_")
    ]


def _dedupe_legend_items(items):
    seen = set()
    filtered = []
    for handle, label in items:
        if label in seen:
            continue
        seen.add(label)
        filtered.append((handle, label))
    return filtered


def _create_bottom_legend(ax, handles, labels, theme: Theme, *, ncol: int):
    legend = ax.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.0, 0.04, 1.0, 0.0),
        bbox_transform=ax.figure.transFigure,
        ncol=ncol,
        mode="expand",
        frameon=True,
        fancybox=False,
        fontsize=theme.legend_size_pt,
        handlelength=1.6,
        columnspacing=1.2,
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
    return legend


def _apply_layout_grid(ax, legend, venue_spec) -> None:
    figure = ax.figure
    current = figure.subplotpars
    figure.subplots_adjust(
        left=max(current.left, 0.18),
        right=min(current.right, 0.97),
        top=0.94 if ax.get_title() else 0.96,
        bottom=max(current.bottom, 0.30 if legend is not None else 0.18),
    )
    _auto_layout_x_tick_labels(ax, venue_spec)
    _auto_layout_y_tick_labels(ax)
    if legend is not None:
        legend = _separate_legend_from_x_axis(ax, legend)
    _reserve_visible_margins(ax, legend)


def _auto_layout_x_tick_labels(ax, venue_spec) -> None:
    figure = ax.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    labels = [label for label in ax.get_xticklabels() if label.get_visible() and label.get_text()]
    if len(labels) <= 1:
        ax._tarchic_x_tick_layout = "horizontal"
        return
    if any(not _is_horizontal_rotation(label.get_rotation()) for label in labels):
        ax._tarchic_x_tick_layout = "manual"
        return

    label_boxes = [label.get_window_extent(renderer) for label in labels]
    label_boxes = [box for box in label_boxes if box.width > 0 and box.height > 0]
    if len(label_boxes) <= 1:
        ax._tarchic_x_tick_layout = "horizontal"
        return

    axes_bbox = ax.get_window_extent(renderer)
    gap_px = _points_to_pixels(renderer, _X_TICK_LABEL_GAP_PT, figure.dpi)
    slot_width_px = axes_bbox.width / max(1, len(label_boxes))
    max_label_width_px = max(box.width for box in label_boxes)
    sorted_boxes = sorted(label_boxes, key=lambda box: box.x0)
    overlaps = any(left.x1 + gap_px > right.x0 for left, right in zip(sorted_boxes, sorted_boxes[1:]))
    if not overlaps and max_label_width_px <= slot_width_px * _X_TICK_LABEL_FIT_FRACTION:
        ax._tarchic_x_tick_layout = "horizontal"
        return

    figure_width_in, figure_height_in = figure.get_size_inches()
    figure_width_px = figure_width_in * figure.dpi
    axes_fraction = max(axes_bbox.width / figure_width_px, 0.05)
    required_axes_width_px = len(label_boxes) * (max_label_width_px + gap_px)
    required_width_in = required_axes_width_px / (figure.dpi * axes_fraction)
    max_width_in = max(figure_width_in, float(getattr(venue_spec, "full_width_in", figure_width_in)))

    if _should_expand_x_tick_labels(figure_width_in, figure_height_in, required_width_in, max_width_in):
        target_width_in = min(required_width_in, max_width_in)
        figure.set_size_inches(target_width_in, figure_height_in, forward=True)
        ax._tarchic_x_tick_layout = "expanded"
        ax._tarchic_x_tick_required_width_in = required_width_in
        figure.canvas.draw()
        return

    for label in labels:
        label.set_rotation(90)
        label.set_rotation_mode("anchor")
        label.set_ha("right")
        label.set_va("center")
    ax.tick_params(axis="x", pad=2.0)
    _align_rotated_x_tick_labels_below_axis(ax, labels)
    ax._tarchic_x_tick_layout = "rotated"
    ax._tarchic_x_tick_required_width_in = required_width_in
    figure.canvas.draw()


def _is_horizontal_rotation(rotation: float) -> bool:
    normalized = float(rotation) % 180.0
    return normalized <= 1e-3 or abs(normalized - 180.0) <= 1e-3


def _should_expand_x_tick_labels(current_width_in: float, current_height_in: float, required_width_in: float, max_width_in: float) -> bool:
    if required_width_in <= current_width_in * 1.01:
        return False
    if required_width_in > max_width_in:
        return False
    expansion = required_width_in / current_width_in
    expanded_aspect = current_height_in / required_width_in
    if expansion <= _X_TICK_SMALL_EXPANSION:
        return True
    return expanded_aspect >= _X_TICK_MIN_EXPANDED_ASPECT and expansion <= _X_TICK_MAX_EXPANSION


def _align_rotated_x_tick_labels_below_axis(ax, labels) -> None:
    for _ in range(4):
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        axes_bbox = ax.get_window_extent(renderer)
        label_boxes = [label.get_window_extent(renderer) for label in labels if label.get_visible() and label.get_text()]
        if not label_boxes:
            return
        gap_px = _points_to_pixels(renderer, _ROTATED_X_TICK_AXIS_GAP_PT, ax.figure.dpi)
        invasion_px = max(box.y1 - (axes_bbox.y0 - gap_px) for box in label_boxes)
        if invasion_px <= 0:
            return
        current_pad = float(ax.xaxis.majorTicks[0].get_pad()) if ax.xaxis.majorTicks else 2.0
        extra_pad_pt = invasion_px * 72.0 / ax.figure.dpi
        ax.tick_params(axis="x", pad=current_pad + extra_pad_pt + _ROTATED_X_TICK_AXIS_GAP_PT)


def _auto_layout_y_tick_labels(ax) -> None:
    figure = ax.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    labels = [label for label in ax.get_yticklabels() if label.get_visible() and label.get_text()]
    if len(labels) <= 1:
        ax._tarchic_y_tick_layout = "horizontal"
        return
    if any(not _is_horizontal_rotation(label.get_rotation()) for label in labels):
        ax._tarchic_y_tick_layout = "manual"
        return

    label_boxes = [label.get_window_extent(renderer) for label in labels]
    label_boxes = [box for box in label_boxes if box.width > 0 and box.height > 0]
    if len(label_boxes) <= 1:
        ax._tarchic_y_tick_layout = "horizontal"
        return

    axes_bbox = ax.get_window_extent(renderer)
    fig_width_px = figure.get_size_inches()[0] * figure.dpi
    edge_pad_px = _FIGURE_EDGE_PAD_PX
    min_label_x = min(box.x0 for box in label_boxes)
    max_label_width = max(box.width for box in label_boxes)

    if min_label_x >= edge_pad_px and max_label_width <= axes_bbox.width * _Y_TICK_ROTATE_WIDTH_FRACTION:
        ax._tarchic_y_tick_layout = "horizontal"
        return

    required_left = ax.figure.subplotpars.left
    if min_label_x < edge_pad_px:
        required_left += (edge_pad_px - min_label_x) / fig_width_px + _Y_TICK_EXPAND_PAD_FRACTION

    if max_label_width <= axes_bbox.width * _Y_TICK_ROTATE_WIDTH_FRACTION:
        if required_left > ax.figure.subplotpars.left:
            ax.figure.subplots_adjust(left=min(_Y_TICK_MAX_LEFT, required_left))
            ax.figure.canvas.draw()
            ax._tarchic_y_tick_layout = "expanded"
        else:
            ax._tarchic_y_tick_layout = "horizontal"
        return

    if _try_rotate_y_tick_labels(ax, labels):
        ax._tarchic_y_tick_layout = "rotated"
        return

    if required_left > ax.figure.subplotpars.left:
        ax.figure.subplots_adjust(left=min(_Y_TICK_MAX_LEFT, required_left))
        ax.figure.canvas.draw()
        ax._tarchic_y_tick_layout = "expanded"
    else:
        ax._tarchic_y_tick_layout = "horizontal"


def _try_rotate_y_tick_labels(ax, labels) -> bool:
    original = [
        (
            label.get_rotation(),
            label.get_rotation_mode(),
            label.get_ha(),
            label.get_va(),
        )
        for label in labels
    ]
    for label in labels:
        label.set_rotation(90)
        label.set_rotation_mode("anchor")
        label.set_ha("right")
        label.set_va("center")
    ax.tick_params(axis="y", pad=2.0)
    ax.figure.canvas.draw()

    renderer = ax.figure.canvas.get_renderer()
    boxes = [label.get_window_extent(renderer) for label in labels if label.get_visible() and label.get_text()]
    if not boxes:
        return True

    fig_height_px = ax.figure.get_size_inches()[1] * ax.figure.dpi
    gap_px = _points_to_pixels(renderer, _ROTATED_Y_TICK_LABEL_GAP_PT, ax.figure.dpi)
    sorted_boxes = sorted(boxes, key=lambda box: box.y0)
    overlaps = any(left.y1 + gap_px > right.y0 for left, right in zip(sorted_boxes, sorted_boxes[1:]))
    out_of_bounds = min(box.y0 for box in boxes) < _FIGURE_EDGE_PAD_PX or max(box.y1 for box in boxes) > fig_height_px - _FIGURE_EDGE_PAD_PX
    if overlaps or out_of_bounds:
        for label, (rotation, rotation_mode, ha, va) in zip(labels, original):
            label.set_rotation(rotation)
            label.set_rotation_mode(rotation_mode)
            label.set_ha(ha)
            label.set_va(va)
        ax.figure.canvas.draw()
        return False

    _align_rotated_y_tick_labels_left_of_axis(ax, labels)
    return True


def _align_rotated_y_tick_labels_left_of_axis(ax, labels) -> None:
    for _ in range(4):
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        axes_bbox = ax.get_window_extent(renderer)
        label_boxes = [label.get_window_extent(renderer) for label in labels if label.get_visible() and label.get_text()]
        if not label_boxes:
            return
        gap_px = _points_to_pixels(renderer, _ROTATED_Y_TICK_AXIS_GAP_PT, ax.figure.dpi)
        invasion_px = max(box.x1 - (axes_bbox.x0 - gap_px) for box in label_boxes)
        if invasion_px <= 0:
            return
        current_pad = float(ax.yaxis.majorTicks[0].get_pad()) if ax.yaxis.majorTicks else 2.0
        extra_pad_pt = invasion_px * 72.0 / ax.figure.dpi
        ax.tick_params(axis="y", pad=current_pad + extra_pad_pt + _ROTATED_Y_TICK_AXIS_GAP_PT)


def _separate_legend_from_x_axis(ax, legend):
    for _ in range(8):
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        axes_bbox = ax.get_window_extent(renderer)
        x_axis_bbox = ax.xaxis.get_tightbbox(renderer)
        if x_axis_bbox is None:
            return legend

        fig_width_px = ax.figure.get_size_inches()[0] * ax.figure.dpi
        fig_height_px = ax.figure.get_size_inches()[1] * ax.figure.dpi
        legend, changed = _fit_legend_to_grid(ax, legend, axes_bbox.width, renderer)
        if changed:
            continue

        legend_bbox = legend.get_window_extent(renderer)
        legend_x_axis_gap_px = _points_to_pixels(renderer, _LEGEND_X_AXIS_GAP_PT, ax.figure.dpi)
        desired_legend_y0 = x_axis_bbox.y0 - legend_x_axis_gap_px - legend_bbox.height
        legend_y0 = max(_FIGURE_EDGE_PAD_PX, desired_legend_y0)
        legend.set_bbox_to_anchor(
            (
                axes_bbox.x0 / fig_width_px,
                legend_y0 / fig_height_px,
                axes_bbox.width / fig_width_px,
                0.0,
            ),
            transform=ax.figure.transFigure,
        )
        if desired_legend_y0 >= _FIGURE_EDGE_PAD_PX:
            return legend

        needed_px = _FIGURE_EDGE_PAD_PX - desired_legend_y0
        subplot = ax.figure.subplotpars
        ax.figure.subplots_adjust(bottom=min(_MAX_LEGEND_BOTTOM, subplot.bottom + needed_px / fig_height_px + 0.01))
    return legend


def _fit_legend_to_grid(ax, legend, available_width_px: float, renderer):
    ncols = _legend_grid_columns(legend, available_width_px, renderer)
    if ncols == getattr(legend, "_ncols", ncols):
        return legend, False
    legend = _create_bottom_legend(
        ax,
        legend._tarchic_handles,
        legend._tarchic_labels,
        legend._tarchic_theme,
        ncol=ncols,
    )
    return legend, True


def _legend_grid_columns(legend, available_width_px: float, renderer) -> int:
    texts = legend.get_texts()
    if not texts:
        return 1

    max_columns = min(len(texts), _MAX_LEGEND_COLUMNS)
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


def _legend_font_px(legend, renderer) -> float:
    texts = legend.get_texts()
    font_size_pt = texts[0].get_fontsize() if texts else 9.0
    return _points_to_pixels(renderer, font_size_pt, legend.figure.dpi)


def _points_to_pixels(renderer, points: float, dpi: float) -> float:
    try:
        return renderer.points_to_pixels(points)
    except AttributeError:
        return points * dpi / 72.0


def _reserve_visible_margins(ax, legend) -> None:
    figure = ax.figure
    for _ in range(4):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        fig_width, fig_height = figure.get_size_inches() * figure.dpi
        tight_bbox = ax.get_tightbbox(renderer)
        boxes = [tight_bbox]
        if legend is not None:
            boxes.append(legend.get_window_extent(renderer))
        left = min(box.x0 for box in boxes)
        bottom = min(box.y0 for box in boxes)
        adjusted = False
        subplot = figure.subplotpars
        pad_px = _FIGURE_EDGE_PAD_PX
        if left < pad_px:
            needed = (pad_px - left) / fig_width
            figure.subplots_adjust(left=min(0.42, subplot.left + needed))
            adjusted = True
        if bottom < pad_px:
            needed = (pad_px - bottom) / fig_height
            figure.subplots_adjust(bottom=min(_max_bottom_margin(ax), subplot.bottom + needed))
            adjusted = True
        if not adjusted:
            return


def _max_bottom_margin(ax) -> float:
    if getattr(ax, "_tarchic_x_tick_layout", None) == "rotated":
        return min(0.90, ax.figure.subplotpars.top - 0.06)
    return 0.50


def _grid_linestyle(style: str):
    if style == "dotted":
        return ":"
    if style == "dashed":
        return (0, (4.5, 3.5))
    return style
