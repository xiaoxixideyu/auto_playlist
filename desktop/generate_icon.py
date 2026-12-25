#!/usr/bin/env python3
"""生成 Elision macOS 原生应用图标 (AppIcon.png & AppIcon.icns)。

视觉哲学（Elision风 — 无界连音 · 声学地平线）：
  - 外廓：macOS Big Sur+ 连续曲率超椭圆，深邃哑光阳极黑曜石钛金底座
    （Deep Obsidian #13151B → #090A0E），搭配极克制的母盘微同心车纹与 CNC 顶光倒角；
  - 地平线：贯穿左右的一道精密声学地平线与蚀刻泛音辅助环，建立瑞士精密仪器的秩序感；
  - 核心徽标（The Elision Wave / 连音双拱）：
      * 由左右两段严格 180° 对称的建筑级半圆拱在中心 (0, 0) 精确垂直相切拼接而成，
        两端以锐利平齐的水平建筑切口稳稳落于地平线上，彻底告别圆润卡通线条；
      * 左上拱（Deck A 呼出）为温润雕塑象牙白（#F6F4EE），
        穿过中心地平线隐接点后无缝融为右下拱（Deck B 接续）的标志性「Elision 声学钴蓝」（#2D5BFF → #4F7BFF）；
      * 无论 16px 菜单栏还是 1024px Dock，都一眼可辨为「Elision 风」。
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "desktop" / "assets"


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _squircle_sdf(xx: np.ndarray, yy: np.ndarray, half_size: float, power: float = 5.15) -> np.ndarray:
    """macOS Big Sur+ 连续曲率超椭圆有符号距离（负值在内部，正值在外部）。"""
    ax = np.abs(xx) / half_size
    ay = np.abs(yy) / half_size
    norm = (ax ** power + ay ** power) ** (1.0 / power)
    return (norm - 1.0) * half_size


def _segment_sdf(
    px: np.ndarray,
    py: np.ndarray,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> np.ndarray:
    """点到线段 AB 的欧氏距离。"""
    pax = px - ax
    pay = py - ay
    bax = bx - ax
    bay = by - ay
    h = np.clip((pax * bax + pay * bay) / max(bax * bax + bay * bay, 1e-8), 0.0, 1.0)
    return np.hypot(pax - bax * h, pay - bay * h)


def _flat_semicircle_sdf(
    px: np.ndarray,
    py: np.ndarray,
    radius: float,
    half_stroke: float,
    upper: bool,
) -> np.ndarray:
    """精确平口半圆拱的真实有符号距离（负值在内部）。

    upper=True 时位于 py <= 0；upper=False 时位于 py >= 0。
    在 py == 0 处具有严格锐利的水平切口（无圆形端帽）。
    """
    sy = -py if upper else py  # sy >= 0 为拱体所在半平面
    r = np.hypot(px, sy)
    # 半平面内的环形距离
    in_ring_d = np.abs(r - radius) - half_stroke
    # 超过切口线 (sy < 0) 时，到左右两个水平平口段 [radius-half_stroke, radius+half_stroke] 的精确距离
    ax = np.abs(px)
    dx_cap = np.maximum(0.0, np.abs(ax - radius) - half_stroke)
    out_d = np.hypot(dx_cap, -sy)
    return np.where(sy >= 0.0, in_ring_d, out_d)


def _alpha_over(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """标准直通 RGBA Alpha 合成（float32 0..1）。"""
    sa = src[..., 3:4]
    da = dst[..., 3:4]
    out_a = sa + da * (1.0 - sa)
    out_rgb = (src[..., :3] * sa + dst[..., :3] * da * (1.0 - sa)) / np.maximum(out_a, 1e-6)
    return np.concatenate([np.clip(out_rgb, 0.0, 1.0), np.clip(out_a, 0.0, 1.0)], axis=-1)


def _to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGBA")


def _from_pil(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0


def _drop_shadow(mask: np.ndarray, dx_px: float, dy_px: float, blur_px: float, opacity: float) -> np.ndarray:
    """将标量形状遮罩生成柔和的物理投影层。"""
    H, W = mask.shape
    shifted = np.zeros_like(mask)
    ix = int(round(dx_px))
    iy = int(round(dy_px))
    src_y0 = max(0, -iy)
    src_y1 = min(H, H - iy)
    src_x0 = max(0, -ix)
    src_x1 = min(W, W - ix)
    dst_y0 = max(0, iy)
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x0 = max(0, ix)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    if src_y1 > src_y0 and src_x1 > src_x0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
    sh = np.zeros((H, W, 4), dtype=np.float32)
    sh[..., 3] = shifted * opacity
    return _from_pil(_to_pil(sh).filter(ImageFilter.GaussianBlur(radius=blur_px)))


def render_icon(size: int = 1024) -> Image.Image:
    S = size * 2
    cx = cy = S * 0.5
    yy_i, xx_i = np.mgrid[0:S, 0:S].astype(np.float32)
    dx = xx_i - cx
    dy = yy_i - cy

    # macOS Big Sur+ 规范：1024 画布内主体 824x824
    half = S * (824.0 / 1024.0) * 0.5
    sdf = _squircle_sdf(dx, dy, half, power=5.15)
    body_mask = 1.0 - _smoothstep(-1.4, 1.4, sdf)

    u = dx / half  # -1..1
    v = dy / half  # -1..1
    pr = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    canvas = np.zeros((S, S, 4), dtype=np.float32)

    # 1. 柔和物理环境投影
    sh_sdf = _squircle_sdf(dx, dy - S * 0.018, half * 0.992, power=5.15)
    sh_alpha = (1.0 - _smoothstep(-2.0, 2.0, sh_sdf)) * 0.36
    sh_img = _to_pil(np.stack([
        np.zeros_like(sh_alpha), np.zeros_like(sh_alpha), np.zeros_like(sh_alpha), sh_alpha
    ], axis=-1)).filter(ImageFilter.GaussianBlur(radius=S * 0.022))
    canvas = _alpha_over(canvas, _from_pil(sh_img))

    # 2. 深邃阳极黑曜石底座（极细微母盘车削纹理 + 克制顶部冷光）
    rng = np.random.default_rng(20261225)
    grain = rng.standard_normal((S, S)).astype(np.float32) * 0.0028
    top_light = np.clip((1.0 - v) * 0.5, 0.0, 1.0) ** 1.45
    aniso = (0.5 + 0.5 * np.cos(2.0 * (ang + 0.55))) ** 2.0
    lathe = (0.5 + 0.5 * np.sin((pr / S) * 320.0 * math.pi)) * _smoothstep(half * 0.14, half * 0.88, pr)

    bg = np.zeros((S, S, 4), dtype=np.float32)
    bg[..., 0] = np.clip(0.044 + 0.038 * top_light + 0.006 * lathe * aniso + grain, 0.0, 1.0)
    bg[..., 1] = np.clip(0.047 + 0.040 * top_light + 0.007 * lathe * aniso + grain, 0.0, 1.0)
    bg[..., 2] = np.clip(0.056 + 0.048 * top_light + 0.009 * lathe * aniso + grain, 0.0, 1.0)
    bg[..., 3] = body_mask
    canvas = _alpha_over(canvas, bg)

    # 3. 精密 CNC 顶光倒角边缘
    bevel_band = _smoothstep(-S * 0.011, -S * 0.002, sdf) * (1.0 - _smoothstep(-1.0, 1.4, sdf))
    bevel_top = np.clip((-v + 0.40) * 0.9, 0.0, 1.0)
    hi_edge = np.zeros((S, S, 4), dtype=np.float32)
    hi_edge[..., 0] = 0.88
    hi_edge[..., 1] = 0.90
    hi_edge[..., 2] = 0.95
    hi_edge[..., 3] = bevel_band * bevel_top * 0.26 * body_mask
    canvas = _alpha_over(canvas, hi_edge)

    # 4. 声学几何底图：精密蚀刻泛音环 + 贯穿地平线（营造 Bang & Olufsen / 瑞士声学仪器秩序感）
    R = half * 0.305           # 主双拱半径（总宽 4R + stroke ≈ 1.38*half，极饱满平衡）
    stroke = half * 0.155      # 干练有力的建筑级笔划宽度
    half_s = stroke * 0.5

    # 左右主拱的对称蚀刻外泛音弧（半径 R + 0.24*half）与贯穿中心的地平线
    r_echo_l = np.hypot(dx + R, dy)
    r_echo_r = np.hypot(dx - R, dy)
    echo_r = R + half * 0.235
    echo_l = (1.0 - _smoothstep(0.0, S * 0.0020, np.abs(r_echo_l - echo_r))) * (dy <= 0.0).astype(np.float32)
    echo_r_m = (1.0 - _smoothstep(0.0, S * 0.0020, np.abs(r_echo_r - echo_r))) * (dy >= 0.0).astype(np.float32)
    # 贯穿地平线：在左右边缘淡出
    horiz_line = (1.0 - _smoothstep(0.0, S * 0.0020, np.abs(dy))) * (1.0 - _smoothstep(half * 0.72, half * 0.90, np.abs(dx)))

    guides_a = np.maximum(np.maximum(echo_l, echo_r_m) * 0.15, horiz_line * 0.24)
    guides = np.zeros((S, S, 4), dtype=np.float32)
    guides[..., 0] = 0.86
    guides[..., 1] = 0.88
    guides[..., 2] = 0.94
    guides[..., 3] = guides_a * body_mask
    canvas = _alpha_over(canvas, guides)

    # 5. 核心雕塑徽标：THE ELISION WAVE（平口精密对称双拱，在原点垂直无界隐接）
    # 左上拱：圆心 (-R, 0)，位于 y <= 0
    # 右下拱：圆心 (+R, 0)，位于 y >= 0
    sdf_upper = _flat_semicircle_sdf(dx + R, dy, R, half_s, upper=True)
    sdf_lower = _flat_semicircle_sdf(dx - R, dy, R, half_s, upper=False)

    # 整体连音外廓（两拱在原点完美相接，形成连续 S-正弦声波）
    sdf_union = np.minimum(sdf_upper, sdf_lower)
    mask_union = 1.0 - _smoothstep(-1.3, 1.3, sdf_union)

    # 5a. 右下钴蓝拱的极克制深海环境漫反射（仅托出层次，绝不刺眼霓虹）
    glow_d = np.hypot((dx - R * 0.82) / (half * 0.56), (dy - R * 0.55) / (half * 0.46))
    cobalt_amb = np.exp(-glow_d * glow_d * 1.55) * 0.20
    glow = np.zeros((S, S, 4), dtype=np.float32)
    glow[..., 0] = 0.14
    glow[..., 1] = 0.34
    glow[..., 2] = 1.00
    glow[..., 3] = cobalt_amb * body_mask
    canvas = _alpha_over(canvas, glow)

    # 5b. 悬浮物理投影
    g_shadow = _drop_shadow(mask_union, 0.0, S * 0.020, S * 0.022, 0.72)
    g_shadow[..., 3] *= body_mask
    canvas = _alpha_over(canvas, g_shadow)

    # 5c. 雕塑表面着色：
    #   - 上半拱 (dy < 0)：温润宣纸象牙白 (#F6F4EE)
    #   - 下半拱 (dy > 0)：标志性 Elision 声学钴蓝 (#2852FF → #4D78FF)
    #   - 穿过地平线中心 (dy ∈ [-0.14R, +0.14R]) 时，在垂直相切脊线上完成丝滑极短的隐接过渡（Elision），
    #     既有清晰的双色建筑秩序，又体现两段乐句无界相融的物理隐喻。
    # 只在中心交接柱 (|dx| < half_s * 1.6) 做丝滑渐变，外侧两端各自保持纯正本色
    center_blend = _smoothstep(-half_s * 1.45, half_s * 1.45, dy)
    is_lower_outer = (dx > 0.0).astype(np.float32)
    in_bridge = 1.0 - _smoothstep(half_s * 1.15, half_s * 1.85, np.abs(dx))
    t_cobalt = is_lower_outer * (1.0 - in_bridge) + center_blend * in_bridge

    # 象牙白通道（顶部微受光）
    top_ivory = np.clip(0.55 - dy / (R * 1.7), 0.0, 1.0)
    iv_r = 0.915 + 0.068 * top_ivory
    iv_g = 0.906 + 0.068 * top_ivory
    iv_b = 0.886 + 0.072 * top_ivory

    # 声学钴蓝通道（清透深邃的国际克莱因蓝，带轻微顶光层次）
    top_cb = np.clip(0.65 - (dy - R * 0.35) / (R * 1.6), 0.0, 1.0)
    cb_r = 0.145 + 0.145 * top_cb
    cb_g = 0.315 + 0.175 * top_cb
    cb_b = 0.960 + 0.040 * top_cb

    # 轻微立体脊线高光，让建筑切面像精磨陶瓷与珐琅
    edge_bevel = 1.0 - _smoothstep(-half_s * 0.95, -half_s * 0.10, sdf_union)
    col_r = iv_r * (1.0 - t_cobalt) + cb_r * t_cobalt + 0.025 * edge_bevel
    col_g = iv_g * (1.0 - t_cobalt) + cb_g * t_cobalt + 0.025 * edge_bevel
    col_b = iv_b * (1.0 - t_cobalt) + cb_b * t_cobalt + 0.030 * edge_bevel

    glyph = np.zeros((S, S, 4), dtype=np.float32)
    glyph[..., 0] = np.clip(col_r, 0.0, 1.0)
    glyph[..., 1] = np.clip(col_g, 0.0, 1.0)
    glyph[..., 2] = np.clip(col_b, 0.0, 1.0)
    glyph[..., 3] = mask_union
    canvas = _alpha_over(canvas, glyph)

    # 5d. 左右两个半圆中心（Deck A / Deck B 声学圆心）各嵌入一颗极克制的精密银点
    dot_r = half * 0.024
    dot_l = 1.0 - _smoothstep(dot_r - 1.2, dot_r + 1.2, np.hypot(dx + R, dy))
    dot_r_m = 1.0 - _smoothstep(dot_r - 1.2, dot_r + 1.2, np.hypot(dx - R, dy))
    dots = np.zeros((S, S, 4), dtype=np.float32)
    dots[..., 0] = 0.95 * dot_l + 0.35 * dot_r_m
    dots[..., 1] = 0.94 * dot_l + 0.56 * dot_r_m
    dots[..., 2] = 0.91 * dot_l + 1.00 * dot_r_m
    dots[..., 3] = np.maximum(dot_l * 0.72, dot_r_m * 0.88) * body_mask
    canvas = _alpha_over(canvas, dots)

    img = _to_pil(canvas)
    return img.resize((size, size), Image.Resampling.LANCZOS)


def build_icns(png_1024: Image.Image, out_icns: Path) -> None:
    """用 macOS 官方 iconutil 生成全分辨率 .icns（16px ~ 1024px @1x/@2x）。"""
    out_icns.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        iconset = Path(td) / "AppIcon.iconset"
        iconset.mkdir()
        specs = [
            ("icon_16x16.png", 16),
            ("icon_16x16@2x.png", 32),
            ("icon_32x32.png", 32),
            ("icon_32x32@2x.png", 64),
            ("icon_128x128.png", 128),
            ("icon_128x128@2x.png", 256),
            ("icon_256x256.png", 256),
            ("icon_256x256@2x.png", 512),
            ("icon_512x512.png", 512),
            ("icon_512x512@2x.png", 1024),
        ]
        for fname, px in specs:
            resized = png_1024 if px == png_1024.width else png_1024.resize((px, px), Image.Resampling.LANCZOS)
            resized.save(iconset / fname, format="PNG")
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(out_icns)], check=True)


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    icon = render_icon(1024)
    png_path = ASSETS_DIR / "AppIcon.png"
    icns_path = ASSETS_DIR / "AppIcon.icns"
    icon.save(png_path, format="PNG")
    if shutil.which("iconutil"):
        build_icns(icon, icns_path)
        print(f"Generated {png_path} and {icns_path}")
    else:
        print(f"Generated {png_path} (iconutil not available on this OS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
