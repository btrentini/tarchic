"""Color theory helpers for Tarchic themes."""

from __future__ import annotations

import colorsys
import math
from collections.abc import Iterable


def normalize_hex(value: str) -> str:
    text = str(value).strip()
    if text.startswith("#"):
        text = text[1:]
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        raise ValueError(f"Expected a 3- or 6-digit hex color, got {value!r}.")
    try:
        int(text, 16)
    except ValueError as exc:
        raise ValueError(f"Invalid hex color {value!r}.") from exc
    return f"#{text.lower()}"


def hex_to_rgb(value: str) -> tuple[float, float, float]:
    text = normalize_hex(value)[1:]
    return tuple(int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def rgb_to_hex(rgb: Iterable[float]) -> str:
    channels = []
    for channel in rgb:
        channels.append(max(0, min(255, round(channel * 255))))
    return "#{:02x}{:02x}{:02x}".format(*channels)


def hex_to_hls(value: str) -> tuple[float, float, float]:
    red, green, blue = hex_to_rgb(value)
    return colorsys.rgb_to_hls(red, green, blue)


def hls_to_hex(hue: float, lightness: float, saturation: float) -> str:
    red, green, blue = colorsys.hls_to_rgb(hue % 1.0, _clamp(lightness), _clamp(saturation))
    return rgb_to_hex((red, green, blue))


def rotate_hue(value: str, degrees: float, *, lightness_delta: float = 0.0, saturation_delta: float = 0.0) -> str:
    hue, lightness, saturation = hex_to_hls(value)
    return hls_to_hex(hue + degrees / 360.0, lightness + lightness_delta, saturation + saturation_delta)


def mix(left: str, right: str, amount: float) -> str:
    t = _clamp(amount)
    left_rgb = hex_to_rgb(left)
    right_rgb = hex_to_rgb(right)
    return rgb_to_hex((left_rgb[i] * (1.0 - t) + right_rgb[i] * t for i in range(3)))


def relative_luminance(value: str) -> float:
    return relative_luminance_rgb(hex_to_rgb(value))


def relative_luminance_rgb(rgb: Iterable[float]) -> float:
    def linearize(channel: float) -> float:
        if channel <= 0.03928:
            return channel / 12.92
        return ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = (linearize(channel) for channel in _rgb_channels(rgb))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast_color(value: str, *, dark: str = "#222222", light: str = "#ffffff") -> str:
    return dark if relative_luminance(value) > 0.42 else light


def contrast_ratio(left: str | Iterable[float], right: str | Iterable[float]) -> float:
    left_luminance = _relative_luminance_any(left)
    right_luminance = _relative_luminance_any(right)
    high, low = max(left_luminance, right_luminance), min(left_luminance, right_luminance)
    return (high + 0.05) / (low + 0.05)


def contrast_text_color(
    background: str | Iterable[float],
    *,
    page_background: str | Iterable[float] = "#ffffff",
    light: str = "#ffffff",
    gray: str = "#555b64",
    dark: str = "#000000",
    min_ratio: float = 4.5,
) -> str:
    """Choose a readable neutral text color for a filled plotting surface.

    The candidates are white, gray, and black. Very light fills use gray when
    it clears the requested contrast threshold; darker fills choose whichever
    of white or black gives stronger contrast.
    """

    background_rgb = _rgb_channels(background, page_background=page_background)
    background_luminance = relative_luminance_rgb(background_rgb)
    gray_ratio = contrast_ratio(background_rgb, gray)
    if background_luminance >= 0.68 and gray_ratio >= min_ratio:
        return normalize_hex(gray)

    light_ratio = contrast_ratio(background_rgb, light)
    dark_ratio = contrast_ratio(background_rgb, dark)
    return normalize_hex(light if light_ratio >= dark_ratio else dark)


def continuous_scale(seed_colors: Iterable[str], n: int = 9) -> list[str]:
    seeds = _unique(normalize_hex(color) for color in seed_colors)
    if not seeds:
        raise ValueError("At least one seed color is required.")
    if n <= 0:
        return []
    if len(seeds) == 1:
        base = seeds[0]
        return _unique(
            [
                rotate_hue(base, 0, lightness_delta=delta)
                for delta in _linspace(0.22, -0.20, n)
            ]
        )[:n]
    if n == 1:
        return [seeds[0]]

    scale = []
    segments = len(seeds) - 1
    for i in range(n):
        position = (i / (n - 1)) * segments
        left_index = min(math.floor(position), segments - 1)
        local_t = position - left_index
        scale.append(mix(seeds[left_index], seeds[left_index + 1], local_t))
    return _unique(scale)


def build_palette(seed_colors: Iterable[str], n: int = 10) -> dict[str, list[str]]:
    seeds = _unique(normalize_hex(color) for color in seed_colors)
    if not 1 <= len(seeds) <= 5:
        raise ValueError("Pass one to five seed colors.")

    analogous = _unique(
        rotate_hue(color, degrees, lightness_delta=delta)
        for color in seeds
        for degrees, delta in [(-35, 0.03), (-18, 0.00), (18, 0.00), (35, -0.03)]
    )
    complementary = _unique(
        rotate_hue(color, 180, lightness_delta=delta)
        for color in seeds
        for delta in [0.0, 0.10, -0.10]
    )
    split_complementary = _unique(
        rotate_hue(color, degrees, lightness_delta=delta)
        for color in seeds
        for degrees, delta in [(150, 0.03), (210, -0.03)]
    )
    triadic = _unique(
        rotate_hue(color, degrees, lightness_delta=delta)
        for color in seeds
        for degrees, delta in [(120, 0.03), (240, -0.03)]
    )
    tonal = _unique(
        rotate_hue(color, 0, lightness_delta=delta, saturation_delta=sat_delta)
        for color in seeds
        for delta, sat_delta in [(0.16, -0.08), (0.08, -0.04), (-0.10, 0.04), (-0.18, 0.02)]
    )
    candidates = _unique([*seeds, *analogous, *complementary, *split_complementary, *triadic, *tonal])

    return {
        "seed": seeds,
        "categorical": _pick_spaced(candidates, n),
        "analogous": analogous,
        "complementary": complementary,
        "split_complementary": split_complementary,
        "triadic": triadic,
        "continuous": continuous_scale(seeds, max(3, n)),
    }


def palette_from_colors(seed_colors: Iterable[str], n: int = 10) -> list[str]:
    return build_palette(seed_colors, n=n)["categorical"]


def _pick_spaced(candidates: list[str], n: int) -> list[str]:
    selected = candidates[:1]
    remaining = candidates[1:]

    while remaining and len(selected) < n:
        best = max(remaining, key=lambda color: min(_distance(color, chosen) for chosen in selected))
        selected.append(best)
        remaining.remove(best)

    return selected[:n]


def _distance(left: str, right: str) -> float:
    left_h, left_l, left_s = hex_to_hls(left)
    right_h, right_l, right_s = hex_to_hls(right)
    hue_distance = abs(left_h - right_h)
    hue_distance = min(hue_distance, 1.0 - hue_distance)
    lum_distance = abs(relative_luminance(left) - relative_luminance(right))
    lightness_distance = abs(left_l - right_l)
    saturation_distance = abs(left_s - right_s)
    return math.sqrt(
        (1.55 * hue_distance) ** 2
        + (0.95 * lum_distance) ** 2
        + (0.35 * lightness_distance) ** 2
        + (0.20 * saturation_distance) ** 2
    )


def _relative_luminance_any(value: str | Iterable[float]) -> float:
    if isinstance(value, str):
        return relative_luminance(value)
    return relative_luminance_rgb(value)


def _rgb_channels(value: str | Iterable[float], *, page_background: str | Iterable[float] = "#ffffff") -> tuple[float, float, float]:
    if isinstance(value, str):
        return hex_to_rgb(value)
    channels = list(value)
    if len(channels) < 3:
        raise ValueError("RGB colors require at least three channels.")
    rgb = tuple(_normalize_channel(channel) for channel in channels[:3])
    alpha = _normalize_channel(channels[3]) if len(channels) >= 4 else 1.0
    if alpha >= 1.0:
        return rgb  # type: ignore[return-value]
    page_rgb = _rgb_channels(page_background)
    return tuple(rgb[index] * alpha + page_rgb[index] * (1.0 - alpha) for index in range(3))  # type: ignore[return-value]


def _normalize_channel(value: float) -> float:
    channel = float(value)
    if channel > 1.0:
        channel /= 255.0
    return _clamp(channel)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _unique(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        normalized = normalize_hex(value)
        if normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result


def _linspace(start: float, stop: float, count: int) -> list[float]:
    if count == 1:
        return [start]
    step = (stop - start) / (count - 1)
    return [start + step * i for i in range(count)]
