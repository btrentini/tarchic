"""Tarchic camera-ready scientific plotting."""

from .api import FigureBundle, figure, pair_diagnostics, save, trajectory_grid, vector_field_grid
from .colors import build_palette, contrast_color, palette_from_colors
from .theme import Theme, create_theme, load_theme, save_theme
from .venues import VenueSpec, figure_size, get_venue

__all__ = [
    "FigureBundle",
    "Theme",
    "VenueSpec",
    "build_palette",
    "contrast_color",
    "create_theme",
    "figure",
    "figure_size",
    "get_venue",
    "load_theme",
    "palette_from_colors",
    "pair_diagnostics",
    "save",
    "save_theme",
    "trajectory_grid",
    "vector_field_grid",
]
