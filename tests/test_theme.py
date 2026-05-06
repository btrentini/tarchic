import json
from pathlib import Path

from tarchic.theme import Theme, create_theme, load_theme


def test_create_theme_generates_palettes():
    theme = create_theme("test", ["#ff66cc", "#00d3ff", "#00846e"])
    assert isinstance(theme, Theme)
    assert theme.titles is False
    assert len(theme.categorical) >= 3


def test_builtin_theme_loads_from_repo_theme_folder():
    theme = load_theme("bruno_pink_cyan_teal")
    assert theme.name == "bruno_pink_cyan_teal"
    assert theme.grid_linestyle == "dotted"
    assert theme.foreground == "#002147"
    assert theme.categorical[:6] == ["#b45877", "#00846e", "#00c2cc", "#002147", "#76b900", "#6b7280"]
    assert theme.legend_size_pt < theme.tick_label_size_pt


def test_builtin_bruno_theme_defines_color_families():
    theme_path = Path(__file__).resolve().parents[1] / "themes" / "bruno_pink_cyan_teal.json"
    raw_theme = json.loads(theme_path.read_text())
    palette = raw_theme["palette"]

    assert palette["brand"]["oxford_university_blue"] == "#002147"
    assert palette["brand"]["nvidia_green"] == "#76b900"
    assert palette["brand"]["pink"] == "#b45877"
    assert palette["brand"]["gray"] == "#6b7280"
    assert set(palette["analogous"]) == set(palette["brand"])
    assert set(palette["complementary"]) == set(palette["brand"])
    assert all(len(colors) == 3 for colors in palette["analogous"].values())


def test_cameleone_v1_theme_loads_from_repo_theme_folder():
    theme = load_theme("cameleone-v1")
    assert theme.name == "cameleone-v1"
    assert theme.seed_colors == ["#0ea5e9", "#2a9fd0", "#1e1e1e", "#f97316", "#21a1d8"]
    assert theme.categorical[:5] == ["#0ea5e9", "#f97316", "#1e1e1e", "#2a9fd0", "#21a1d8"]
    assert theme.foreground == "#1e1e1e"
    assert theme.legend_size_pt < theme.tick_label_size_pt


def test_nvidia_green_theme_loads_with_aliases_and_color_families():
    theme = load_theme("nvidia")
    alias = load_theme("NVIDIA Green")
    theme_path = Path(__file__).resolve().parents[1] / "themes" / "nvidia_green.json"
    raw_theme = json.loads(theme_path.read_text())
    palette = raw_theme["palette"]

    assert theme.name == "NVIDIA Green"
    assert alias.name == "NVIDIA Green"
    assert theme.seed_colors[0] == "#76b900"
    assert theme.categorical[:6] == ["#76b900", "#1a1f16", "#8b3dff", "#00a36c", "#c8327a", "#5f7f00"]
    assert theme.foreground == "#1a1f16"
    assert theme.grid_linestyle == "dotted"
    assert palette["brand"]["nvidia_green"] == "#76b900"
    assert "nvidia_green" in palette["analogous"]
    assert "nvidia_green" in palette["complementary"]
    assert all(len(colors) == 3 for colors in palette["analogous"].values())
    assert all(len(colors) == 3 for colors in palette["complementary"].values())


def test_university_of_oxford_theme_loads_with_aliases_and_families():
    theme = load_theme("University of Oxford")
    alias = load_theme("oxford")
    theme_path = Path(__file__).resolve().parents[1] / "themes" / "university_of_oxford.json"
    raw_theme = json.loads(theme_path.read_text())
    palette = raw_theme["palette"]

    assert theme.name == "University of Oxford"
    assert alias.name == "University of Oxford"
    assert theme.foreground == "#002147"
    assert theme.categorical[:6] == ["#002147", "#fb5607", "#00aab4", "#aa1a2d", "#426a5a", "#e2c044"]
    assert theme.grid_linestyle == "dotted"
    assert palette["official"]["oxford_blue"] == "#002147"
    assert palette["official"]["oxford_royal_blue"] == "#1D42A6"
    assert "oxford_blue" in palette["analogous"]
    assert "oxford_blue" in palette["complementary"]
    assert all(len(colors) == 3 for colors in palette["analogous"].values())
    assert all(len(colors) == 3 for colors in palette["complementary"].values())


def test_tarchic_default_theme_loads_with_aliases_and_venue_analysis():
    theme = load_theme()
    alias = load_theme("default")
    named = load_theme("tarchic_default")
    theme_path = Path(__file__).resolve().parents[1] / "themes" / "tarchic_default.json"
    raw_theme = json.loads(theme_path.read_text())

    assert theme.name == "tarchic_default"
    assert alias.name == "tarchic_default"
    assert named.name == "tarchic_default"
    assert theme.seed_colors[:4] == ["#00846e", "#b45877", "#00a2b8", "#8f4f63"]
    assert theme.categorical[:6] == ["#00846e", "#b45877", "#00a2b8", "#8f4f63", "#2f4858", "#d4869a"]
    assert theme.continuous[:4] == ["#004d4a", "#006d77", "#00846e", "#00a2b8"]
    assert theme.grid_linestyle == "dashed"
    assert theme.grid_linewidth_pt == 0.55
    assert theme.axis_label_size_pt == 10.0
    assert theme.tick_label_size_pt == 8.0
    assert theme.legend_size_pt == 7.0
    assert theme.legend_size_pt < theme.tick_label_size_pt
    assert raw_theme["palette"]["venue_analysis"]["common"]["body_font_pt"] == 10
    assert raw_theme["palette"]["venue_analysis"]["single_column_venues"]["column_width_in"] == 5.5
    assert raw_theme["palette"]["venue_analysis"]["two_column_venues"]["full_width_in"] == 6.75
    assert raw_theme["palette"]["brand"]["teal"] == "#00846e"
    assert raw_theme["palette"]["brand"]["rose"] == "#b45877"


def test_legacy_orange_blue_theme_remains_available():
    theme = load_theme("orange_blue")
    assert theme.name == "tarchic_orange_blue"
    assert theme.categorical[:2] == ["#1f5f9f", "#d8741f"]
    assert theme.grid_linewidth_pt > load_theme().grid_linewidth_pt
