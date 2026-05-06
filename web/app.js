const state = {
  seeds: ["#00846e", "#b45877", "#00a2b8", "#8f4f63", "#2f4858"],
  mode: "categorical",
  venue: "neurips26",
};

const venueWidths = {
  neurips26: 5.5,
  iclr26: 5.5,
  icml26: 3.25,
};

const seedControls = document.querySelector("#seedControls");
const paletteStrip = document.querySelector("#paletteStrip");
const jsonOutput = document.querySelector("#jsonOutput");
const modeLabel = document.querySelector("#modeLabel");
const canvas = document.querySelector("#plotCanvas");
const ctx = canvas.getContext("2d");

document.querySelector("#addSeed").addEventListener("click", () => {
  if (state.seeds.length >= 6) return;
  state.seeds.push("#6b7280");
  render();
});

document.querySelectorAll(".segment").forEach((button) => {
  button.addEventListener("click", () => {
    state.mode = button.dataset.mode;
    document.querySelectorAll(".segment").forEach((item) => item.classList.toggle("active", item === button));
    render();
  });
});

document.querySelectorAll(".venue").forEach((button) => {
  button.addEventListener("click", () => {
    state.venue = button.dataset.venue;
    document.querySelectorAll(".venue").forEach((item) => item.classList.toggle("active", item === button));
    render();
  });
});

["themeName", "titles", "padding", "gridAlpha"].forEach((id) => {
  document.querySelector(`#${id}`).addEventListener("input", render);
});

document.querySelector("#copyJson").addEventListener("click", async () => {
  await navigator.clipboard.writeText(jsonOutput.textContent);
});

document.querySelector("#downloadJson").addEventListener("click", () => {
  const themeName = document.querySelector("#themeName").value.trim() || "tarchic_theme";
  const blob = new Blob([jsonOutput.textContent + "\n"], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `${themeName.replace(/[^a-z0-9_-]/gi, "_")}.json`;
  link.click();
  URL.revokeObjectURL(link.href);
});

function render() {
  renderSeedControls();
  const palette = buildPalette(state.seeds, 10);
  const modeColors = palette[state.mode] || palette.categorical;
  renderSwatches(modeColors);
  renderPreview(palette);
  renderJson(palette);
  modeLabel.textContent = `${labelForMode(state.mode)} palette`;
}

function renderSeedControls() {
  seedControls.innerHTML = "";
  state.seeds.forEach((seed, index) => {
    const row = document.createElement("div");
    row.className = "seed-row";

    const color = document.createElement("input");
    color.type = "color";
    color.value = seed;
    color.addEventListener("input", () => {
      state.seeds[index] = color.value;
      text.value = color.value;
      render();
    });

    const text = document.createElement("input");
    text.type = "text";
    text.value = seed;
    text.addEventListener("input", () => {
      if (/^#?[0-9a-f]{6}$/i.test(text.value.trim())) {
        state.seeds[index] = normalizeHex(text.value);
        render();
      }
    });

    const remove = document.createElement("button");
    remove.className = "icon-button";
    remove.type = "button";
    remove.textContent = "x";
    remove.disabled = state.seeds.length <= 1;
    remove.addEventListener("click", () => {
      state.seeds.splice(index, 1);
      render();
    });

    row.append(color, text, remove);
    seedControls.append(row);
  });
}

function renderSwatches(colors) {
  paletteStrip.innerHTML = "";
  colors.forEach((color) => {
    const swatch = document.createElement("div");
    swatch.className = "swatch";
    swatch.style.background = color;
    swatch.style.color = contrastColor(color);
    swatch.textContent = color;
    paletteStrip.append(swatch);
  });
}

function renderPreview(palette) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const widthScale = venueWidths[state.venue] / 5.5;
  const plot = {
    left: 105,
    top: 48,
    width: Math.floor(720 * widthScale),
    height: 360,
  };
  plot.width = Math.max(470, Math.min(760, plot.width));

  ctx.strokeStyle = "#c7cdd4";
  ctx.lineWidth = 1.0;
  ctx.setLineDash([7, 5]);
  for (let i = 0; i <= 5; i += 1) {
    const y = plot.top + (plot.height / 5) * i;
    line(plot.left, y, plot.left + plot.width, y);
  }
  for (let i = 0; i <= 6; i += 1) {
    const x = plot.left + (plot.width / 6) * i;
    line(x, plot.top, x, plot.top + plot.height);
  }

  ctx.setLineDash([]);
  ctx.strokeStyle = "#222222";
  ctx.lineWidth = 1.2;
  line(plot.left - 1, plot.top, plot.left - 1, plot.top + plot.height + 1);
  line(plot.left - 1, plot.top + plot.height + 1, plot.left + plot.width, plot.top + plot.height + 1);

  const colors = palette.categorical;
  const xs = [0, 1, 2, 3, 4, 5, 6];
  const series = [
    xs.map((x) => 0.28 + 0.08 * x + 0.08 * Math.sin(x * 0.9)),
    xs.map((x) => 0.34 + 0.065 * x + 0.05 * Math.cos(x * 1.1)),
    xs.map((x) => 0.20 + 0.09 * x + 0.06 * Math.sin(x * 0.7 + 1.2)),
  ];

  series.forEach((values, index) => {
    ctx.strokeStyle = colors[index % colors.length];
    ctx.fillStyle = colors[index % colors.length];
    ctx.lineWidth = 3;
    ctx.beginPath();
    values.forEach((value, pointIndex) => {
      const px = plot.left + (plot.width / (xs.length - 1)) * pointIndex;
      const py = plot.top + plot.height - value * plot.height;
      if (pointIndex === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    values.forEach((value, pointIndex) => {
      const px = plot.left + (plot.width / (xs.length - 1)) * pointIndex;
      const py = plot.top + plot.height - value * plot.height;
      ctx.beginPath();
      ctx.arc(px, py, 4, 0, Math.PI * 2);
      ctx.fill();
    });
  });

  ctx.fillStyle = "#222222";
  ctx.font = "18px Inter, sans-serif";
  ctx.fillText("Step", plot.left + plot.width / 2 - 18, plot.top + plot.height + 58);
  ctx.save();
  ctx.translate(36, plot.top + plot.height / 2 + 32);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Score", 0, 0);
  ctx.restore();

  drawLegend(plot, colors);
}

function drawLegend(plot, colors) {
  const labels = ["Method A", "Method B", "Method C"];
  const startX = plot.left + plot.width / 2 - 150;
  const y = plot.top + plot.height + 92;
  labels.forEach((label, index) => {
    const x = startX + index * 112;
    ctx.strokeStyle = colors[index % colors.length];
    ctx.lineWidth = 3;
    line(x, y, x + 24, y);
    ctx.fillStyle = colors[index % colors.length];
    ctx.beginPath();
    ctx.arc(x + 12, y, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#222222";
    ctx.font = "15px Inter, sans-serif";
    ctx.fillText(label, x + 32, y + 5);
  });
}

function renderJson(palette) {
  const themeName = document.querySelector("#themeName").value.trim() || "tarchic_theme";
  const theme = {
    name: themeName,
    seed_colors: state.seeds,
    palette,
    style: {
      background: "#ffffff",
      foreground: "#24272c",
      grid_color: "#c7cdd4",
      grid_alpha: Number(document.querySelector("#gridAlpha").value),
      grid_linewidth_pt: 0.55,
      grid_linestyle: "dashed",
      axis_label_size_pt: 10,
      tick_label_size_pt: 8,
      legend_size_pt: 7,
      line_width_pt: 1.4,
      marker_size_pt: 3.7,
      spine_linewidth_pt: 0.8,
      spine_offset_pt: 1,
      data_margin: Number(document.querySelector("#padding").value),
      titles: document.querySelector("#titles").checked,
      font_family: "STIXGeneral",
    },
  };
  jsonOutput.textContent = JSON.stringify(theme, null, 2);
}

function buildPalette(seedColors, n) {
  const seeds = unique(seedColors.map(normalizeHex));
  const analogous = unique(seeds.flatMap((color) => [-35, -18, 18, 35].map((d) => rotateHue(color, d))));
  const complementary = unique(seeds.flatMap((color) => [rotateHue(color, 180), rotateHue(color, 180, 0.1), rotateHue(color, 180, -0.1)]));
  const splitComplementary = unique(seeds.flatMap((color) => [rotateHue(color, 150, 0.03), rotateHue(color, 210, -0.03)]));
  const triadic = unique(seeds.flatMap((color) => [rotateHue(color, 120, 0.03), rotateHue(color, 240, -0.03)]));
  const tonal = unique(seeds.flatMap((color) => [rotateHue(color, 0, 0.16, -0.08), rotateHue(color, 0, 0.08, -0.04), rotateHue(color, 0, -0.1, 0.04), rotateHue(color, 0, -0.18, 0.02)]));
  const candidates = unique([...seeds, ...analogous, ...complementary, ...splitComplementary, ...triadic, ...tonal]);
  return {
    seed: seeds,
    categorical: pickSpaced(candidates, n),
    analogous,
    complementary,
    split_complementary: splitComplementary,
    triadic,
    continuous: continuousScale(seeds, n),
  };
}

function normalizeHex(value) {
  let text = value.trim().toLowerCase();
  if (!text.startsWith("#")) text = `#${text}`;
  return text;
}

function rotateHue(hex, degrees, lightDelta = 0, satDelta = 0) {
  const [h, s, l] = rgbToHsl(hexToRgb(hex));
  return rgbToHex(hslToRgb([(h + degrees + 360) % 360, clamp(s + satDelta), clamp(l + lightDelta)]));
}

function continuousScale(seeds, n) {
  if (seeds.length === 1) return Array.from({ length: n }, (_, i) => rotateHue(seeds[0], 0, 0.22 - (0.42 * i) / Math.max(1, n - 1)));
  return Array.from({ length: n }, (_, i) => {
    const position = (i / Math.max(1, n - 1)) * (seeds.length - 1);
    const left = Math.min(Math.floor(position), seeds.length - 2);
    return mix(seeds[left], seeds[left + 1], position - left);
  });
}

function pickSpaced(candidates, n) {
  const selected = [candidates[0]];
  const remaining = candidates.slice(1);
  while (selected.length < n && remaining.length) {
    let bestIndex = 0;
    let bestScore = -1;
    remaining.forEach((color, index) => {
      const score = Math.min(...selected.map((chosen) => colorDistance(color, chosen)));
      if (score > bestScore) {
        bestScore = score;
        bestIndex = index;
      }
    });
    selected.push(remaining.splice(bestIndex, 1)[0]);
  }
  return selected;
}

function colorDistance(left, right) {
  const [lh, ls, ll] = rgbToHsl(hexToRgb(left));
  const [rh, rs, rl] = rgbToHsl(hexToRgb(right));
  const hue = Math.min(Math.abs(lh - rh), 360 - Math.abs(lh - rh)) / 360;
  return Math.hypot(1.55 * hue, 0.35 * Math.abs(ll - rl), 0.2 * Math.abs(ls - rs), 0.95 * Math.abs(luminance(left) - luminance(right)));
}

function mix(left, right, amount) {
  const l = hexToRgb(left);
  const r = hexToRgb(right);
  return rgbToHex(l.map((channel, index) => channel * (1 - amount) + r[index] * amount));
}

function hexToRgb(hex) {
  const text = normalizeHex(hex).slice(1);
  return [0, 2, 4].map((i) => parseInt(text.slice(i, i + 2), 16) / 255);
}

function rgbToHex(rgb) {
  return `#${rgb.map((channel) => Math.round(clamp(channel) * 255).toString(16).padStart(2, "0")).join("")}`;
}

function rgbToHsl([r, g, b]) {
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  let h = 0;
  let s = 0;
  const l = (max + min) / 2;
  if (max !== min) {
    const d = max - min;
    s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
    if (max === r) h = (g - b) / d + (g < b ? 6 : 0);
    else if (max === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    h *= 60;
  }
  return [h, s, l];
}

function hslToRgb([h, s, l]) {
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c / 2;
  let rgb = [0, 0, 0];
  if (h < 60) rgb = [c, x, 0];
  else if (h < 120) rgb = [x, c, 0];
  else if (h < 180) rgb = [0, c, x];
  else if (h < 240) rgb = [0, x, c];
  else if (h < 300) rgb = [x, 0, c];
  else rgb = [c, 0, x];
  return rgb.map((channel) => channel + m);
}

function luminance(hex) {
  const [r, g, b] = hexToRgb(hex).map((channel) => (channel <= 0.03928 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrastColor(hex) {
  return luminance(hex) > 0.42 ? "#222222" : "#ffffff";
}

function line(x1, y1, x2, y2) {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function clamp(value) {
  return Math.max(0, Math.min(1, value));
}

function unique(values) {
  return [...new Set(values)];
}

function labelForMode(mode) {
  return {
    categorical: "Categorical",
    analogous: "Analogous",
    complementary: "Complementary",
    triadic: "Triadic",
    continuous: "Continuous scale",
  }[mode] || "Categorical";
}

render();
