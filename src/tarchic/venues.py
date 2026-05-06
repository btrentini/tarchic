"""Venue presets derived from official paper templates."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real


STANDARD_FIGURE_HEIGHT_IN = 3.0


@dataclass(frozen=True)
class VenueSpec:
    name: str
    family: str
    year: int
    layout: str
    body_font_pt: float
    leading_pt: float
    text_width_in: float
    text_height_in: float
    column_width_in: float
    full_width_in: float
    min_line_width_pt: float
    caption_font_pt: float
    source_dir: str


VENUES: dict[str, VenueSpec] = {
    "iclr25": VenueSpec("iclr25", "ICLR", 2025, "single", 10, 11, 5.5, 9.0, 5.5, 5.5, 0.5, 9, "sty/iclr25"),
    "iclr26": VenueSpec("iclr26", "ICLR", 2026, "single", 10, 11, 5.5, 9.0, 5.5, 5.5, 0.5, 9, "sty/iclr26"),
    "neurips25": VenueSpec("neurips25", "NeurIPS", 2025, "single", 10, 11, 5.5, 9.0, 5.5, 5.5, 0.5, 9, "sty/neurips25"),
    "neurips26": VenueSpec("neurips26", "NeurIPS", 2026, "single", 10, 11, 5.5, 9.0, 5.5, 5.5, 0.5, 9, "sty/neurips26"),
    "icml25": VenueSpec("icml25", "ICML", 2025, "two-column", 10, 11, 6.75, 9.0, 3.25, 6.75, 0.5, 9, "sty/icml25"),
    "icml26": VenueSpec("icml26", "ICML", 2026, "two-column", 10, 11, 6.75, 9.0, 3.25, 6.75, 0.5, 9, "sty/icml26"),
}


ALIASES = {
    "iclr": "iclr26",
    "neurips": "neurips26",
    "nips": "neurips26",
    "icml": "icml26",
}


def get_venue(name: str | VenueSpec = "neurips26") -> VenueSpec:
    if isinstance(name, VenueSpec):
        return name
    key = name.lower().replace("_", "").replace("-", "")
    key = ALIASES.get(key, key)
    try:
        return VENUES[key]
    except KeyError as exc:
        known = ", ".join(sorted(VENUES))
        raise KeyError(f"Unknown venue {name!r}. Known venues: {known}.") from exc


def figure_size(venue: str | VenueSpec = "neurips26", *, width: str | Real = "column", aspect: float = 0.68) -> tuple[float, float]:
    spec = get_venue(venue)
    # Keep height stable across chart kinds and widths; aspect remains accepted for source compatibility.
    _ = aspect
    if isinstance(width, Real):
        figure_width = float(width)
        return (figure_width, STANDARD_FIGURE_HEIGHT_IN)

    width_key = width.lower().replace("_", "-")
    if width_key in {"full", "text", "wide"}:
        figure_width = spec.full_width_in
    elif width_key in {"column", "single"}:
        figure_width = spec.column_width_in
    else:
        try:
            figure_width = float(width_key)
        except ValueError as exc:
            raise ValueError("width must be 'column', 'full', or a numeric inch value.") from exc
    return (figure_width, STANDARD_FIGURE_HEIGHT_IN)
