"""Theme serialization and lookup."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .colors import build_palette, normalize_hex


DEFAULT_SEEDS = ["#00846e", "#b45877", "#00a2b8", "#8f4f63", "#2f4858", "#6b7280"]
DEFAULT_CATEGORICAL = [
    "#00846e",
    "#b45877",
    "#00a2b8",
    "#8f4f63",
    "#2f4858",
    "#d4869a",
    "#006d77",
    "#6b7280",
    "#b8a6b4",
    "#159957",
    "#734d87",
    "#cf3f4d",
]
DEFAULT_CONTINUOUS = [
    "#004d4a",
    "#006d77",
    "#00846e",
    "#00a2b8",
    "#d9f0ef",
    "#f2d9e1",
    "#d4869a",
    "#b45877",
    "#8f4f63",
    "#57283a",
]


@dataclass(frozen=True)
class Theme:
    name: str
    seed_colors: list[str] = field(default_factory=lambda: list(DEFAULT_SEEDS))
    categorical: list[str] = field(default_factory=lambda: list(DEFAULT_CATEGORICAL))
    continuous: list[str] = field(default_factory=lambda: list(DEFAULT_CONTINUOUS))
    background: str = "#ffffff"
    foreground: str = "#24272c"
    grid_color: str = "#c7cdd4"
    grid_alpha: float = 0.82
    grid_linewidth_pt: float = 0.55
    grid_linestyle: str = "dashed"
    axis_label_size_pt: float = 10.0
    tick_label_size_pt: float = 8.0
    legend_size_pt: float = 7.0
    title_size_pt: float = 10.0
    line_width_pt: float = 1.4
    marker_size_pt: float = 3.7
    spine_linewidth_pt: float = 0.8
    spine_offset_pt: float = 1.0
    data_margin: float = 0.025
    titles: bool = False
    font_family: str = "STIXGeneral"

    def __post_init__(self) -> None:
        palette = None
        if not self.categorical or not self.continuous:
            palette = build_palette(self.seed_colors, n=max(10, len(self.seed_colors)))
        object.__setattr__(self, "seed_colors", [normalize_hex(color) for color in self.seed_colors])
        if not self.categorical:
            object.__setattr__(self, "categorical", palette["categorical"] if palette else [])
        else:
            object.__setattr__(self, "categorical", [normalize_hex(color) for color in self.categorical])
        if not self.continuous:
            object.__setattr__(self, "continuous", palette["continuous"] if palette else [])
        else:
            object.__setattr__(self, "continuous", [normalize_hex(color) for color in self.continuous])
        object.__setattr__(self, "background", normalize_hex(self.background))
        object.__setattr__(self, "foreground", normalize_hex(self.foreground))
        object.__setattr__(self, "grid_color", normalize_hex(self.grid_color))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Theme":
        style = data.get("style", {})
        palette = data.get("palette", {})
        seed_colors = data.get("seed_colors") or palette.get("seed") or data.get("colors") or DEFAULT_SEEDS
        return cls(
            name=data.get("name", "custom"),
            seed_colors=list(seed_colors),
            categorical=list(data.get("categorical") or palette.get("categorical") or []),
            continuous=list(data.get("continuous") or palette.get("continuous") or []),
            background=style.get("background", data.get("background", "#ffffff")),
            foreground=style.get("foreground", data.get("foreground", "#24272c")),
            grid_color=style.get("grid_color", data.get("grid_color", "#c7cdd4")),
            grid_alpha=float(style.get("grid_alpha", data.get("grid_alpha", 0.82))),
            grid_linewidth_pt=float(style.get("grid_linewidth_pt", data.get("grid_linewidth_pt", 0.55))),
            grid_linestyle=style.get("grid_linestyle", data.get("grid_linestyle", "dashed")),
            axis_label_size_pt=float(style.get("axis_label_size_pt", data.get("axis_label_size_pt", 10.0))),
            tick_label_size_pt=float(style.get("tick_label_size_pt", data.get("tick_label_size_pt", 8.0))),
            legend_size_pt=float(style.get("legend_size_pt", data.get("legend_size_pt", 7.0))),
            title_size_pt=float(style.get("title_size_pt", data.get("title_size_pt", 10.0))),
            line_width_pt=float(style.get("line_width_pt", data.get("line_width_pt", 1.4))),
            marker_size_pt=float(style.get("marker_size_pt", data.get("marker_size_pt", 3.7))),
            spine_linewidth_pt=float(style.get("spine_linewidth_pt", data.get("spine_linewidth_pt", 0.8))),
            spine_offset_pt=float(style.get("spine_offset_pt", data.get("spine_offset_pt", 1.0))),
            data_margin=float(style.get("data_margin", data.get("data_margin", 0.025))),
            titles=bool(style.get("titles", data.get("titles", False))),
            font_family=style.get("font_family", data.get("font_family", "STIXGeneral")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def create_theme(name: str, seed_colors: list[str], *, n: int = 10) -> Theme:
    palette = build_palette(seed_colors, n=n)
    return Theme(
        name=name,
        seed_colors=palette["seed"],
        categorical=palette["categorical"],
        continuous=palette["continuous"],
    )


def default_theme() -> Theme:
    return Theme(
        name="tarchic_default",
        seed_colors=list(DEFAULT_SEEDS),
        categorical=list(DEFAULT_CATEGORICAL),
        continuous=list(DEFAULT_CONTINUOUS),
    )


def load_theme(name_or_path: str | Path | Theme | dict[str, Any] | None = None) -> Theme:
    if name_or_path is None:
        return _load_named_or_default("tarchic_default")
    if isinstance(name_or_path, Theme):
        return name_or_path
    if isinstance(name_or_path, dict):
        return Theme.from_dict(name_or_path)

    text = str(name_or_path)
    theme_key = text.lower().replace("-", "_").replace(" ", "_")
    if theme_key in {"default", "tarchic", "tarchic_default"}:
        return _load_named_or_default("tarchic_default")
    if theme_key in {"orange_blue", "tarchic_orange_blue"}:
        return _load_named_or_default("tarchic_orange_blue")
    if theme_key in {"bruno", "bruno_pink_cyan_teal"}:
        return _load_named_or_default("bruno_pink_cyan_teal")
    if theme_key in {"nvidia", "nvidia_green"}:
        return _load_named_or_default("nvidia_green")
    if theme_key in {"oxford", "university_of_oxford", "oxford_university"}:
        return _load_named_or_default("university_of_oxford")

    path = Path(text).expanduser()
    candidates = [path]
    if path.suffix != ".json":
        candidates.append(path.with_suffix(".json"))
    for base in _theme_search_dirs():
        candidates.append(base / text)
        if not text.endswith(".json"):
            candidates.append(base / f"{text}.json")

    for candidate in candidates:
        if candidate.exists():
            with candidate.open("r", encoding="utf-8") as handle:
                return Theme.from_dict(json.load(handle))

    raise FileNotFoundError(f"Theme {name_or_path!r} was not found in themes/ or as a path.")


def save_theme(theme: Theme, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(theme.to_dict(), handle, indent=2)
        handle.write("\n")
    return output


def _load_named_or_default(name: str) -> Theme:
    try:
        return load_theme(f"{name}.json")
    except FileNotFoundError:
        return default_theme()


def _theme_search_dirs() -> list[Path]:
    roots = [Path.cwd() / "themes"]
    repo_root = Path(__file__).resolve().parents[2]
    roots.append(repo_root / "themes")
    return roots
