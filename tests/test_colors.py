from tarchic.colors import build_palette, contrast_color, contrast_text_color, normalize_hex


def test_normalize_hex_expands_short_form():
    assert normalize_hex("#0af") == "#00aaff"


def test_palette_contains_requested_sizes_and_seed_colors():
    palette = build_palette(["#da35c7", "#00d3ff", "#00846e"], n=8)
    assert palette["seed"] == ["#da35c7", "#00d3ff", "#00846e"]
    assert len(palette["categorical"]) == 8
    assert len(set(palette["categorical"])) == 8
    assert len(palette["continuous"]) >= 8


def test_contrast_color_selects_readable_text_color():
    assert contrast_color("#ffffff") == "#222222"
    assert contrast_color("#111111") == "#ffffff"


def test_contrast_text_color_selects_white_gray_or_black():
    assert contrast_text_color("#101010") == "#ffffff"
    assert contrast_text_color("#999999") == "#000000"
    assert contrast_text_color("#f7f7f7") == "#555b64"
    assert contrast_text_color((0.0, 0.0, 0.0, 0.20), page_background="#ffffff") == "#000000"
