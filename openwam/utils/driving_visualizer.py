"""Driving-VLA (alondyaw) Surround-View Cockpit visualizer.

Renders ONE sample of a training/eval batch into a high-resolution (4K-class)
autonomous-driving cockpit dashboard (``[H, W, 3]`` uint8 RGB array) and
optionally writes ``<output_path>/visuals/step_<n>.png`` plus a dark-theme
``index.html`` gallery:

    +-----------------------------------+-------------+--------------------+
    |           [ cam_front ]           |             |     a_lon(t)       |
    | [front_left][front_tele][front_rt]|  BEV Radar  +--------------------+
    | [rear_left ][   rear   ][rear_rt ]|             |     dyaw(t)        |
    +-----------------------------------+-------------+--------------------+
    | Driving State & Token Summary     |     Prompt (VLM Input)           |
    +-----------------------------------+----------------------------------+

All 7 cameras are tightly packed into a single zero-waste pixel collage:
- ``cam_front`` spans the full width across the top as the hero forward view.
- ``cam_rear_left`` / ``cam_rear_right`` align cleanly in width with
  ``cam_front_left`` / ``cam_front_right``.
- ``cam_front_tele`` and ``cam_rear`` fill the center column with exact row
  height alignment and uniform hairline spacing.
- BEV Ego Radar sits immediately to the right of all cameras at full height so
  trajectories, distance rings, and metrics have ample room.
"""

from __future__ import annotations

import html
import logging
import os
import re
import textwrap
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["render_training_sample", "write_gallery_html"]

_KNOWN_SLOTS = (
    "front_left",
    "front_tele",
    "front",
    "front_right",
    "rear_left",
    "rear_right",
    "rear",
)

_VEHICLE_LENGTH_M = 4.5
_VEHICLE_WIDTH_M = 2.0
_BEV_MAX_DIST_M = 45.0
_BEV_MIN_STEPS = 10

# Dark cockpit palette
_BG_CANVAS = "#0d1117"
_BG_CARD = "#161b22"
_BG_INNER = "#0f141b"
_BORDER = "#30363d"
_GRID = "#21262d"
_TEXT = "#e6edf3"
_TEXT_MUTED = "#8b949e"
_ACCENT_BLUE = "#58a6ff"
_COLOR_GT = "#3fb950"
_COLOR_PRED = "#f85149"
_COLOR_BASE = "#79c0ff"


def _match_cam(name: str, key: str) -> bool:
    return key in name


def _find_cam(cams: List[str], key: str, taken: List[str]) -> Optional[str]:
    """Best camera for ``key``: exact ``cam_<key>``, else a substring hit that is
    not a better match for another slot (so ``front`` never picks ``front_left``)."""
    cands = [c for c in cams if c not in taken]
    exact = f"cam_{key}"
    if exact in cands:
        return exact
    others = [k for k in _KNOWN_SLOTS if k != key]
    for c in cands:
        if not _match_cam(c, key):
            continue
        if any(_match_cam(c, o) and len(o) > len(key) for o in others):
            continue
        return c
    return None


def _frame_to_rgb(frame) -> Optional[np.ndarray]:
    """[3, H, W] float frame -> [H, W, 3] uint8."""
    arr = np.asarray(frame, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 3:
        return None
    arr = np.transpose(arr, (1, 2, 0))
    if arr.min() < -1e-3 or arr.max() > 1.001:
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / max(hi - lo, 1e-6)
    return (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)


def _last_frame(batch, cam: str, b: int) -> Optional[np.ndarray]:
    by_cam = getattr(batch, "pixel_values_by_cam", None)
    if not by_cam or cam not in by_cam:
        return None
    t = by_cam[cam][b]
    return _frame_to_rgb(t[-1].float().cpu().numpy())


def _prompt_text(batch, b: int) -> str:
    prompt = getattr(batch, "prompt", None)
    if prompt is None:
        return "(no prompt text in batch)"
    try:
        text = prompt[b]
    except (IndexError, TypeError, KeyError):
        return "(no prompt text in batch)"
    return str(text)


def _metrics(gt: np.ndarray, pred: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    diff = np.linalg.norm(pred[:, :2] - gt[:, :2], axis=-1)
    n = max(int(valid.sum()), 1)
    ade = float((diff * valid).sum() / n)
    last = int(valid.cumsum().argmax())
    return {"ade": ade, "fde": float(diff[last])}


def _baseline(gt: np.ndarray, v0: float, dt: float) -> np.ndarray:
    t = (np.arange(1, gt.shape[0] + 1, dtype=np.float32)) * dt
    return np.stack([v0 * t, np.zeros_like(t)], axis=-1)


def _parse_prompt_summary(prompt: str, valid_count: int, total_steps: int) -> List[Tuple[str, str]]:
    """Extract human-readable driving state fields from the raw VLM prompt."""
    vx_m = re.search(r"V_x\s*=\s*([-\d.]+)\s*m/s", prompt)
    vy_m = re.search(r"V_y\s*=\s*([-\d.]+)\s*m/s", prompt)
    lim_m = re.search(r"speed limit on this road is currently\s*([^\.\n]*)", prompt, re.IGNORECASE)
    nav_m = re.search(r"Navigation instructions:\s*([^\.\n]+)", prompt)
    wpts_m = re.search(r"navigation points are\s*(\[[^\]]*\])", prompt, re.IGNORECASE)

    speed_str = (
        f"Vx={vx_m.group(1)} m/s, Vy={vy_m.group(1)} m/s"
        if (vx_m and vy_m)
        else (f"Vx={vx_m.group(1)} m/s" if vx_m else "N/A")
    )
    lim_val = lim_m.group(1).strip() if lim_m else ""
    if not lim_val or lim_val == "m/s":
        lim_val = "unspecified"
    nav_str = nav_m.group(1).strip() if nav_m else "N/A"
    wpts_str = wpts_m.group(1).strip() if wpts_m else "[]"
    n_vis = prompt.count("<|vision_start|>")
    has_traj = "<|traj_start|>" in prompt

    return [
        ("Ego Velocity", speed_str),
        ("Speed Limit", lim_val),
        ("Instruction", nav_str),
        ("Nav Waypoints", wpts_str),
        ("Valid Horizon", f"{valid_count} / {total_steps} steps"),
        ("VLM Tokens", f"vision={n_vis}  traj_start={'OK' if has_traj else 'MISSING'}"),
    ]


def _load_badge_font(size: int = 24):
    from PIL import ImageFont

    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ):
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _aspect(rgb: Optional[np.ndarray], default: float = 1.0) -> float:
    if rgb is None or rgb.shape[0] <= 0:
        return default
    return float(rgb.shape[1]) / float(rgb.shape[0])


def _render_badge_tile(rgb: np.ndarray, label: str, target_w: int, target_h: int, font) -> "Image.Image":
    from PIL import Image, ImageDraw

    orig_h, orig_w = rgb.shape[:2]
    scale = target_w / max(orig_w, 1)
    pil_img = Image.fromarray(rgb).resize((target_w, target_h), Image.Resampling.LANCZOS).convert("RGBA")
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Crisp 1px border + dark capsule badge with camera name, input size, and scale
    draw.rectangle((0, 0, target_w - 1, target_h - 1), outline=(48, 54, 61, 255), width=2)
    text = f"{label} · {orig_w}×{orig_h} ({scale:.1f}x)"
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 10, 6
    draw.rounded_rectangle(
        (8, 8, 8 + tw + 2 * pad_x, 8 + th + 2 * pad_y),
        radius=5,
        fill=(13, 17, 23, 205),
        outline=(60, 68, 77, 255),
        width=1,
    )
    draw.text((8 + pad_x, 8 + pad_y - bbox[1]), text, font=font, fill=(240, 246, 252, 255))
    return Image.alpha_composite(pil_img, overlay).convert("RGB")


def _build_tight_surround_collage(
    cam_items: Dict[str, tuple[Optional[str], Optional[np.ndarray]]],
    gap: int = 10,
) -> Optional[np.ndarray]:
    """Pack all 7 cameras into a zero-hole rectangular pixel collage.

    Layout:
      Top row    : cam_front (full width hero)
      Bottom left: cam_front_left over cam_rear_left (same exact width w_wing)
      Bottom mid : cam_front_tele over cam_rear (width w_center solved so all 3 cols match height)
      Bottom rgt : cam_front_right over cam_rear_right (same exact width w_wing)
    """
    from PIL import Image

    _, img_front = cam_items.get("front", (None, None))
    _, img_tele = cam_items.get("front_tele", (None, None))
    _, img_fl = cam_items.get("front_left", (None, None))
    _, img_fr = cam_items.get("front_right", (None, None))
    _, img_rl = cam_items.get("rear_left", (None, None))
    _, img_rr = cam_items.get("rear_right", (None, None))
    _, img_rear = cam_items.get("rear", (None, None))

    if all(x is None for _, x in cam_items.values()):
        return None

    # Solve exact wing vs center widths so left, center, and right columns have identical height!
    h_per_w_left = (1.0 / _aspect(img_fl, 1.08)) + (1.0 / _aspect(img_rl, 1.22))
    h_per_w_right = (1.0 / _aspect(img_fr, 1.08)) + (1.0 / _aspect(img_rr, 1.22))
    h_per_w_side = max(h_per_w_left, h_per_w_right)
    h_per_w_center = (1.0 / _aspect(img_tele, 2.0)) + (1.0 / _aspect(img_rear, 2.0))

    # Keep front_left / rear_left at crisp ~540px width (center ~945px, full front hero ~2045px)
    w_wing = 540
    w_center = max(int(round(w_wing * (h_per_w_side / max(h_per_w_center, 0.25)))), w_wing)
    total_w = 2 * w_wing + w_center + 2 * gap

    font_hero = _load_badge_font(size=28)
    font_tile = _load_badge_font(size=22)

    # Exact integer pixel heights
    tiles_to_place: List[tuple[int, int, "Image.Image"]] = []

    y_bot = 0
    if img_front is not None:
        h_front = int(round(total_w / _aspect(img_front, 2.0)))
        name_f = cam_items["front"][0] or "cam_front"
        tiles_to_place.append((0, 0, _render_badge_tile(img_front, name_f, total_w, h_front, font_hero)))
        y_bot = h_front + gap

    # Helper to compute stacked pair heights inside fixed column width (exact aspect ratio for top, fill remainder for bottom if <2px rounding)
    def _stack_pair(col_x: int, col_w: int, top_key: str, bot_key: str, target_col_h: Optional[int] = None) -> int:
        n_top, i_top = cam_items.get(top_key, (None, None))
        n_bot, i_bot = cam_items.get(bot_key, (None, None))
        if i_top is None and i_bot is None:
            return 0
        if i_top is not None and i_bot is not None:
            h1 = int(round(col_w / _aspect(i_top)))
            h2 = int(round(col_w / _aspect(i_bot)))
            if target_col_h is not None:
                # Preserve top aspect ratio; absorb tiny 1-2px rounding delta cleanly on bottom image
                h2 = max(target_col_h - h1 - gap, 16)
            tiles_to_place.append((col_x, y_bot, _render_badge_tile(i_top, n_top or top_key, col_w, h1, font_tile)))
            tiles_to_place.append((col_x, y_bot + h1 + gap, _render_badge_tile(i_bot, n_bot or bot_key, col_w, h2, font_tile)))
            return h1 + gap + h2
        only_name, only_img = (n_top or top_key, i_top) if i_top is not None else (n_bot or bot_key, i_bot)
        h_only = target_col_h if target_col_h is not None else int(round(col_w / _aspect(only_img)))
        tiles_to_place.append((col_x, y_bot, _render_badge_tile(only_img, only_name, col_w, h_only, font_tile)))
        return h_only

    h_left = _stack_pair(0, w_wing, "front_left", "rear_left")
    x_center = w_wing + gap
    x_right = x_center + w_center + gap
    col_target_h = h_left if h_left > 0 else None
    h_mid = _stack_pair(x_center, w_center, "front_tele", "rear", target_col_h=col_target_h)
    h_right = _stack_pair(x_right, w_wing, "front_right", "rear_right", target_col_h=col_target_h)

    bot_h = max(h_left, h_mid, h_right, 0)
    total_h = y_bot + bot_h
    if total_h <= 0:
        return None

    canvas = Image.new("RGB", (total_w, total_h), (13, 17, 23))
    for px, py, tile in tiles_to_place:
        canvas.paste(tile, (px, py))
    return np.asarray(canvas)


def _style_card_ax(ax, *, bg: str = _BG_CARD, border: str = _BORDER) -> None:
    ax.set_facecolor(bg)
    for spine in ax.spines.values():
        spine.set_edgecolor(border)
        spine.set_linewidth(1.1)


def _draw_bev(
    ax,
    gt,
    pred,
    base,
    valid,
    v0: float,
    title: str,
    *,
    max_dist_m: float = _BEV_MAX_DIST_M,
    min_steps: int = _BEV_MIN_STEPS,
    dt: float = 0.1,
) -> None:
    from matplotlib.patches import Arc, Rectangle

    _style_card_ax(ax, bg=_BG_INNER, border=_BORDER)

    n_valid = max(int(valid.sum()), 1)
    within = np.nonzero(gt[:n_valid, 0] > max_dist_m)[0]
    n_show = int(within[0]) if within.size else n_valid
    n_show = max(min(n_show, gt.shape[0]), min(min_steps, gt.shape[0]))
    sl = slice(0, n_show)
    gt, pred, base, valid = (
        gt[sl],
        None if pred is None else pred[sl],
        None if base is None else base[sl],
        valid[sl],
    )

    ax.set_aspect("equal", adjustable="box")
    ax.axhline(0.0, color=_GRID, lw=1.0)
    ax.axvline(0.0, color=_GRID, lw=1.0)

    pts = [gt[valid]] + ([pred[valid]] if pred is not None else []) + ([base] if base is not None else [])
    pts = np.concatenate(pts, axis=0) if pts else np.zeros((1, 2))
    lim_x = max(float(np.abs(pts[:, 0]).max()) * 1.12, 12.0)
    lim_y = max(float(np.abs(pts[:, 1]).max()) * 1.6, lim_x * 0.34, 8.0)

    for r in range(10, int(lim_x) + 1, 10):
        ax.add_patch(Arc((0, 0), 2 * r, 2 * r, angle=0, theta1=15, theta2=165, color="#2a323f", lw=1.0, ls=":"))
        lx = -r * np.sin(np.deg2rad(28))
        ly = r * np.cos(np.deg2rad(28))
        if abs(lx) < lim_y * 0.92 and ly < lim_x * 0.95:
            ax.text(lx, ly, f"{r}m", color=_TEXT_MUTED, fontsize=8.5, ha="left", va="bottom")

    ax.add_patch(
        Rectangle(
            (-_VEHICLE_WIDTH_M / 2, -_VEHICLE_LENGTH_M / 2),
            _VEHICLE_WIDTH_M,
            _VEHICLE_LENGTH_M,
            fc="#21262d",
            ec=_ACCENT_BLUE,
            lw=1.5,
            zorder=4,
        )
    )
    ax.annotate(
        "",
        xy=(0, _VEHICLE_LENGTH_M / 2 + 1.8),
        xytext=(0, _VEHICLE_LENGTH_M / 2 - 0.3),
        arrowprops=dict(arrowstyle="-|>", color=_ACCENT_BLUE, lw=1.6),
        zorder=5,
    )

    if base is not None:
        ax.plot(base[:, 1], base[:, 0], "--", color=_COLOR_BASE, lw=1.5, alpha=0.8, label=f"const-v ({v0:.1f} m/s)")
    ax.plot(gt[valid, 1], gt[valid, 0], "-", color=_COLOR_GT, lw=2.8, label="GT", zorder=3)
    ax.plot(gt[::10, 1], gt[::10, 0], "o", color=_COLOR_GT, ms=4.5, zorder=3)
    if pred is not None:
        ax.plot(pred[valid, 1], pred[valid, 0], "-", color=_COLOR_PRED, lw=2.8, label="Pred", zorder=4)
        ax.plot(pred[::10, 1], pred[::10, 0], "o", color=_COLOR_PRED, ms=4.5, zorder=4)

    ax.set_xlim(lim_y, -lim_y)
    ax.set_ylim(-lim_x * 0.12, lim_x)
    ax.set_xlabel("y left (m)", color=_TEXT_MUTED, fontsize=10)
    ax.set_ylabel("x forward (m)", color=_TEXT_MUTED, fontsize=10)
    ax.tick_params(colors=_TEXT_MUTED, labelsize=9)
    ax.grid(color=_GRID, lw=0.7, alpha=0.7)
    if n_show < n_valid:
        title += f" · {n_show * dt:.1f}/{n_valid * dt:.1f}s"
    ax.set_title(title, color=_TEXT, fontsize=10.8, fontweight="bold", pad=8)
    leg = ax.legend(fontsize=9, loc="upper right", facecolor=_BG_CARD, edgecolor=_BORDER, labelcolor=_TEXT)
    leg.get_frame().set_alpha(0.92)


def _adaptive_ylim(*series: np.ndarray, pad: float = 0.18) -> tuple[float, float]:
    vals = np.concatenate([np.asarray(s, dtype=np.float64).reshape(-1) for s in series if s is not None])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return -1.0, 1.0
    lo, hi = float(vals.min()), float(vals.max())
    span = hi - lo
    if span <= 1e-9:
        margin = max(abs(lo) * 0.5, 1e-3)
        return lo - margin, hi + margin
    margin = span * pad
    return lo - margin, hi + margin


def _draw_curve(ax, t, gt, pred, valid, name: str, unit: str) -> None:
    _style_card_ax(ax, bg=_BG_CARD, border=_BORDER)
    ax.axhline(0.0, color="#484f58", lw=1.0, ls="--", alpha=0.75)
    ax.plot(t, gt, "-", color=_COLOR_GT, lw=2.4, label="GT")
    ax.fill_between(t, 0.0, gt, color=_COLOR_GT, alpha=0.10)
    if pred is not None:
        ax.plot(t, pred, "-", color=_COLOR_PRED, lw=2.4, label="Pred")
        ax.fill_between(t, 0.0, pred, color=_COLOR_PRED, alpha=0.09)
    lo, hi = _adaptive_ylim(gt[valid] if valid.any() else gt, pred if pred is None else (pred[valid] if valid.any() else pred))
    ax.set_ylim(lo, hi)
    ax.set_xlim(float(t[0]), float(t[-1]))
    mean_abs = float(np.abs(gt[valid] if valid.any() else gt).mean())
    ax.set_title(
        f"{name}(t)   mean|{name}|={mean_abs:.3g} {unit}   range=[{lo:.3g}, {hi:.3g}]",
        color=_TEXT,
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=7,
    )
    ax.set_xlabel("t (s)", color=_TEXT_MUTED, fontsize=9.5)
    ax.set_ylabel(unit, color=_TEXT_MUTED, fontsize=9.5)
    ax.tick_params(colors=_TEXT_MUTED, labelsize=9)
    ax.grid(color=_GRID, lw=0.8)
    ax.legend(fontsize=9, loc="upper right", facecolor=_BG_INNER, edgecolor=_BORDER, labelcolor=_TEXT)


def _draw_summary_and_prompt(ax_summary, ax_prompt, prompt: str, valid_count: int, total_steps: int) -> None:
    _style_card_ax(ax_summary, bg=_BG_CARD, border=_BORDER)
    ax_summary.set_xticks([])
    ax_summary.set_yticks([])
    ax_summary.set_title("Driving State & Token Summary", color=_TEXT, fontsize=11, fontweight="bold", loc="left", pad=6)

    fields = _parse_prompt_summary(prompt, valid_count, total_steps)
    y = 0.87
    step_y = 0.145
    for k, v in fields:
        ax_summary.text(0.03, y, f"{k}:", transform=ax_summary.transAxes, va="top", ha="left", fontsize=10, fontweight="bold", color=_ACCENT_BLUE)
        val_display = v if len(v) <= 44 else v[:41] + "..."
        ax_summary.text(0.35, y, val_display, transform=ax_summary.transAxes, va="top", ha="left", fontsize=10, color=_TEXT, family="monospace")
        y -= step_y

    _style_card_ax(ax_prompt, bg=_BG_CARD, border=_BORDER)
    ax_prompt.set_xticks([])
    ax_prompt.set_yticks([])
    ax_prompt.set_title("Prompt (VLM Input)", color=_TEXT, fontsize=11, fontweight="bold", loc="left", pad=6)

    raw = prompt if len(prompt) <= 2400 else prompt[:2400] + " ..."
    wrapped_lines = [textwrap.fill(line, width=175) if line.strip() else "" for line in raw.splitlines()]
    wrapped = "\n".join(wrapped_lines)
    ax_prompt.text(
        0.015,
        0.94,
        wrapped,
        transform=ax_prompt.transAxes,
        va="top",
        ha="left",
        fontsize=9.2,
        linespacing=1.24,
        family="monospace",
        color="#c9d1d9",
    )


def write_gallery_html(vis_dir: str, files: List[str]) -> None:
    """Dependency-free dark cockpit gallery: step slider + prev/next keys."""
    items = sorted(files)
    slides = "".join(f'<img class="slide" src="{html.escape(f)}" style="display:none">' for f in items)
    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>OpenWAM Driving Visuals</title>
<style>
body{{margin:0;background:{_BG_CANVAS};color:{_TEXT};font-family:system-ui,-apple-system,sans-serif}}
#bar{{position:sticky;top:0;background:{_BG_CARD};border-bottom:1px solid {_BORDER};padding:10px 16px;display:flex;gap:12px;align-items:center}}
button{{background:#21262d;color:{_TEXT};border:1px solid {_BORDER};border-radius:6px;padding:4px 12px;cursor:pointer}}
button:hover{{background:#30363d}}
img.slide{{max-width:98vw;max-height:calc(100vh - 56px);display:block;margin:8px auto;border-radius:6px}}
</style></head><body>
<div id="bar"><button onclick="step(-1)">&lt; Prev</button><input id="rng" type="range" min="0" max="{max(len(items) - 1, 0)}" value="{max(len(items) - 1, 0)}" style="flex:1" oninput="show(+this.value)">
<button onclick="step(1)">Next &gt;</button><span id="lbl" style="font-family:monospace;color:{_TEXT_MUTED}"></span></div>
{slides}
<script>
const imgs=[...document.querySelectorAll('img.slide')];
function show(i){{imgs.forEach((e,k)=>e.style.display=k===i?'block':'none');document.getElementById('rng').value=i;document.getElementById('lbl').textContent=imgs[i]?imgs[i].getAttribute('src'):'';}}
function step(d){{show(Math.min(Math.max(+document.getElementById('rng').value+d,0),imgs.length-1));}}
document.addEventListener('keydown',e=>{{if(e.key==='ArrowLeft')step(-1);if(e.key==='ArrowRight')step(1);}});
show(imgs.length-1);
</script></body></html>"""
    with open(os.path.join(vis_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)


def render_training_sample(
    batch,
    *,
    architecture=None,
    sample_index: int = 0,
    step: Optional[int] = None,
    output_path: Optional[str] = None,
    dt: float = 0.1,
) -> Optional[np.ndarray]:
    """Render ``batch[sample_index]`` into a crisp high-res cockpit PNG/RGB array."""
    import matplotlib

    if matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = int(sample_index)
    gt_t = getattr(batch, "gt_future_trajectory", None)
    if gt_t is None:
        return None
    gt = gt_t[b].float().cpu().numpy()
    valid = np.ones(gt.shape[0], dtype=bool)
    mask = getattr(batch, "trajectory_mask", None)
    if mask is not None:
        valid = mask[b].bool().cpu().numpy().reshape(-1)[: gt.shape[0]]
    ego = getattr(batch, "ego_current_state", None)
    v0 = float(ego[b, 3]) if ego is not None else 0.0
    base = _baseline(gt, v0, dt) if ego is not None else None
    gt_alon = getattr(batch, "gt_future_alon", None)
    gt_dyaw = getattr(batch, "gt_future_dyaw", None)
    gt_alon = gt_alon[b].float().cpu().numpy().reshape(-1) if gt_alon is not None else np.zeros(gt.shape[0])
    gt_dyaw = gt_dyaw[b].float().cpu().numpy().reshape(-1) if gt_dyaw is not None else np.zeros(gt.shape[0])

    head = getattr(architecture, "action_backbone", None) if architecture is not None else None
    last = getattr(head, "last_prediction", None) if head is not None else None
    pred = alon_p = dyaw_p = None
    if last is not None:
        pred = last["waypoints"][b].float().cpu().numpy()[:, :2]
        alon_p = last["alon"][b].float().cpu().numpy().reshape(-1)
        dyaw_p = last["dyaw"][b].float().cpu().numpy().reshape(-1)
        if pred.shape[0] != gt.shape[0]:
            pred = alon_p = dyaw_p = None

    m_pred = _metrics(gt, pred, valid) if pred is not None else {"ade": float("nan"), "fde": float("nan")}
    m_base = _metrics(gt, base, valid)
    step_tag = f"step {step}" if step is not None else "eval"

    # High-resolution output (~4320 x 2556 px) so zooming stays sharp
    fig = plt.figure(figsize=(24, 14.2), dpi=180, facecolor=_BG_CANVAS)
    outer_gs = fig.add_gridspec(2, 1, height_ratios=[3.6, 1.45], hspace=0.12)

    # Top body: 7-Camera Collage (Left) | Large BEV Radar (Center) | Control Curves (Right)
    body_gs = outer_gs[0].subgridspec(1, 3, width_ratios=[1.50, 0.88, 1.12], wspace=0.08)

    by_cam = getattr(batch, "pixel_values_by_cam", None) or {}
    cams = list(by_cam.keys())
    taken: List[str] = []
    cam_items: Dict[str, tuple[Optional[str], Optional[np.ndarray]]] = {}
    for slot_key in ("front", "front_tele", "front_left", "front_right", "rear_left", "rear_right", "rear"):
        cam = _find_cam(cams, slot_key, taken)
        if cam is not None:
            taken.append(cam)
            cam_items[slot_key] = (cam, _last_frame(batch, cam, b))
        else:
            cam_items[slot_key] = (None, None)

    collage = _build_tight_surround_collage(cam_items, gap=10)
    ax_cams = fig.add_subplot(body_gs[0, 0])
    ax_cams.set_facecolor(_BG_CANVAS)
    ax_cams.axis("off")
    if collage is not None:
        ax_cams.imshow(collage)

    ax_bev = fig.add_subplot(body_gs[0, 1])
    bev_title = f"BEV Ego Radar [{step_tag}]"
    if pred is not None:
        bev_title += f"  ·  ADE={m_pred['ade']:.2f}m  FDE={m_pred['fde']:.2f}m"
    else:
        bev_title += f"  ·  const-v ADE={m_base['ade']:.2f}m"
    _draw_bev(ax_bev, gt, pred, base, valid, v0, bev_title, dt=dt)

    ctrl_gs = body_gs[0, 2].subgridspec(2, 1, hspace=0.28)
    t = (np.arange(1, gt.shape[0] + 1, dtype=np.float32)) * dt
    _draw_curve(fig.add_subplot(ctrl_gs[0, 0]), t, gt_alon, alon_p, valid, "a_lon", "m/s²")
    _draw_curve(fig.add_subplot(ctrl_gs[1, 0]), t, gt_dyaw, dyaw_p, valid, "dyaw", "rad/s")

    # Bottom strip: Structured summary (left) + Full Prompt (right)
    bot_gs = outer_gs[1].subgridspec(1, 2, width_ratios=[1.0, 2.55], wspace=0.05)
    _draw_summary_and_prompt(
        fig.add_subplot(bot_gs[0, 0]),
        fig.add_subplot(bot_gs[0, 1]),
        _prompt_text(batch, b),
        int(valid.sum()),
        len(valid),
    )

    header = (
        f"Sample {b}   ·   {step_tag}   ·   v₀ = {v0:.2f} m/s   ·   "
        f"|a_lon| mean = {np.abs(gt_alon).mean():.3f} m/s²   ·   "
        f"|dyaw| mean = {np.abs(gt_dyaw).mean():.4f} rad/s"
    )
    if pred is not None:
        header += f"   ·   Pred ADE = {m_pred['ade']:.2f} m  |  FDE = {m_pred['fde']:.2f} m"
    fig.suptitle(header, color=_TEXT, fontsize=13.5, fontweight="bold", y=0.97)

    fig.subplots_adjust(left=0.02, right=0.985, top=0.915, bottom=0.03)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)

    if output_path:
        vis_dir = os.path.join(output_path, "visuals")
        os.makedirs(vis_dir, exist_ok=True)
        name = f"{'step_' + str(step).zfill(6) if step is not None else 'sample_' + str(b).zfill(4)}.png"
        fig2_path = os.path.join(vis_dir, name)
        import matplotlib.image as mpimg

        mpimg.imsave(fig2_path, image)
        write_gallery_html(vis_dir, [f for f in os.listdir(vis_dir) if f.endswith(".png")])
    return image
