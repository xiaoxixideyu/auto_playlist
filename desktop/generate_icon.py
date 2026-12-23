#!/usr/bin/env python3
"""生成 Auto-DJ macOS 原生应用图标 (AppIcon.png & AppIcon.icns)。

视觉概念：深邃暗黑工作室盘面上的双 Deck 无缝交接唱盘（CDJ Jog Wheel）——
  - macOS Big Sur+ 标准 824/1024 连续曲率超椭圆（Squircle）底座 + 柔和底部投影；
  - 精细拉丝黑胶/阳极氧化唱盘，带各向异性双束金属光泽与同心微音槽；
  - 外圈发光双色 LED 环形灯带：左侧电光青（Deck A）经靛紫平滑过渡到右侧琥珀金（Deck B）；
  - 中心显示屏呈现 Cyan → Indigo → Amber 渐变律动波形与精密主轴；
  - 右上角极简拉丝金属唱臂与青光 Cue 指示点，小尺寸下仍一眼识别为 DJ 台。
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "desktop" / "assets"


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _squircle_sdf(xx: np.ndarray, yy: np.ndarray, half_size: float, power: float = 4.6) -> np.ndarray:
    """macOS 连续曲率超椭圆近似有符号距离（负值在内部，正值在外部）。"""
    ax = np.abs(xx) / half_size
    ay = np.abs(yy) / half_size
    norm = (ax ** power + ay ** power) ** (1.0 / power)
    return (norm - 1.0) * half_size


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


def render_icon(size: int = 1024) -> Image.Image:
    # 2x 超采样绘制，最终 Lanczos 缩放到目标分辨率以获得极高边缘锐度
    S = size * 2
    cx = cy = S * 0.5
    yy_i, xx_i = np.mgrid[0:S, 0:S].astype(np.float32)
    dx = xx_i - cx
    dy = yy_i - cy

    # macOS Big Sur+ 图标规范：1024 画布内主体约 824x824（半径 412 -> 2x 为 824）
    half = S * (824.0 / 1024.0) * 0.5
    sdf = _squircle_sdf(dx, dy, half, power=5.15)
    body_mask = 1.0 - _smoothstep(-1.5, 1.5, sdf)

    canvas = np.zeros((S, S, 4), dtype=np.float32)

    # 1. 柔和 macOS 底部环境投影
    sh_sdf = _squircle_sdf(dx, dy - S * 0.018, half * 0.992, power=5.15)
    sh_alpha = (1.0 - _smoothstep(-2.0, 2.0, sh_sdf)) * 0.42
    sh_img = _to_pil(np.stack([
        np.zeros_like(sh_alpha), np.zeros_like(sh_alpha), np.zeros_like(sh_alpha), sh_alpha
    ], axis=-1)).filter(ImageFilter.GaussianBlur(radius=S * 0.024))
    canvas = _alpha_over(canvas, _from_pil(sh_img))

    # 2. 深邃工作室黑曜石底座（带顶部微光 + 左右 Deck 氛围微染）
    u = dx / half  # -1..1
    v = dy / half  # -1..1
    r_norm = np.sqrt(u * u + v * v)

    bg_r = 0.055 + 0.040 * np.clip(1.0 - r_norm * 0.85, 0.0, 1.0)
    bg_g = 0.072 + 0.048 * np.clip(1.0 - r_norm * 0.85, 0.0, 1.0)
    bg_b = 0.118 + 0.068 * np.clip(1.0 - r_norm * 0.85, 0.0, 1.0)

    # 左下 Deck A 青色氛围光 + 右上 Deck B 琥珀氛围光
    glow_a = np.exp(-((u + 0.52) ** 2 + (v + 0.18) ** 2) * 1.9) * 0.18
    glow_b = np.exp(-((u - 0.52) ** 2 + (v - 0.22) ** 2) * 1.9) * 0.16
    top_spec = np.clip((1.0 - (v + 1.0) * 0.65), 0.0, 1.0) ** 2.2 * 0.07

    bg = np.zeros((S, S, 4), dtype=np.float32)
    bg[..., 0] = np.clip(bg_r + glow_a * 0.22 + glow_b * 0.96 + top_spec * 0.8, 0.0, 1.0)
    bg[..., 1] = np.clip(bg_g + glow_a * 0.74 + glow_b * 0.62 + top_spec * 0.9, 0.0, 1.0)
    bg[..., 2] = np.clip(bg_b + glow_a * 0.98 + glow_b * 0.10 + top_spec * 1.0, 0.0, 1.0)
    bg[..., 3] = body_mask
    canvas = _alpha_over(canvas, bg)

    # 3. 底座精细玻璃高光内描边（顶部亮、底部收敛）
    rim_band = _smoothstep(-S * 0.008, -S * 0.002, sdf) * (1.0 - _smoothstep(-1.0, 1.5, sdf))
    rim_lit = 0.10 + 0.26 * np.clip((-v + 0.6) * 0.7, 0.0, 1.0)
    rim = np.zeros((S, S, 4), dtype=np.float32)
    rim[..., 0] = 0.72
    rim[..., 1] = 0.82
    rim[..., 2] = 1.00
    rim[..., 3] = rim_band * rim_lit * body_mask
    canvas = _alpha_over(canvas, rim)

    # 4. 唱盘中心（略向左下微移以平衡右上角唱臂构图）
    pcx = cx - S * 0.022
    pcy = cy + S * 0.014
    pdx = xx_i - pcx
    pdy = yy_i - pcy
    pr = np.sqrt(pdx * pdx + pdy * pdy)
    ang = np.arctan2(pdy, pdx)  # -pi..pi

    # 唱盘外圈微凹槽阴影
    r_outer = S * 0.305
    well_shadow = (1.0 - _smoothstep(r_outer * 0.96, r_outer * 1.08, pr)) * 0.55
    ws_layer = np.zeros((S, S, 4), dtype=np.float32)
    ws_layer[..., 3] = well_shadow * body_mask
    canvas = _alpha_over(canvas, ws_layer)

    # 5. 双 Deck 融合发光 LED 外环（电光青 Deck A → 靛紫融合 → 琥珀金 Deck B）
    r_ring_mid = S * 0.292
    ring_half_w = S * 0.0185
    ring_dist = np.abs(pr - r_ring_mid)
    ring_core = 1.0 - _smoothstep(ring_half_w * 0.72, ring_half_w * 1.12, ring_dist)

    # 角度色彩映射：左侧(-pi / pi)与左上偏电光青，过渡经上下靛紫，右侧(0)偏琥珀金
    # 使用 cos(ang - 0.35) 做丝滑渐变：-1 = Deck A 青，0 = Indigo 过渡，+1 = Deck B 琥珀
    t_blend = 0.5 + 0.5 * np.cos(ang - 0.32)
    c_cyan = np.array([0.18, 0.78, 1.00], dtype=np.float32)
    c_indigo = np.array([0.46, 0.44, 0.98], dtype=np.float32)
    c_amber = np.array([1.00, 0.64, 0.12], dtype=np.float32)

    low_w = np.clip(1.0 - t_blend * 2.0, 0.0, 1.0)[..., None]
    mid_w = (1.0 - np.abs(t_blend * 2.0 - 1.0))[..., None]
    high_w = np.clip(t_blend * 2.0 - 1.0, 0.0, 1.0)[..., None]
    ring_rgb = c_cyan * low_w + c_indigo * mid_w + c_amber * high_w

    # 霓虹外溢光晕（Gaussian bloom）
    glow_layer = np.zeros((S, S, 4), dtype=np.float32)
    glow_layer[..., :3] = ring_rgb
    glow_layer[..., 3] = ring_core * 0.85
    glow_blur = _from_pil(_to_pil(glow_layer).filter(ImageFilter.GaussianBlur(radius=S * 0.024)))
    glow_blur[..., 3] *= body_mask
    canvas = _alpha_over(canvas, glow_blur)

    # 锐利 LED 灯环主体（含中心高光条）
    ring_hi = 1.0 - _smoothstep(0.0, ring_half_w * 0.55, ring_dist)
    ring_layer = np.zeros((S, S, 4), dtype=np.float32)
    ring_layer[..., :3] = np.clip(ring_rgb + ring_hi[..., None] * 0.28, 0.0, 1.0)
    ring_layer[..., 3] = ring_core * body_mask
    canvas = _alpha_over(canvas, ring_layer)

    # 6. 黑胶 / 精密加工唱盘盘面（带同心微音槽 + 各向异性蝴蝶结金属高光）
    r_disc = S * 0.266
    disc_mask = 1.0 - _smoothstep(r_disc - 1.5, r_disc + 1.5, pr)

    # 同心音槽纹理（微弱而精致，避免摩尔纹）
    groove_freq = (pr / S) * 280.0
    grooves = 0.5 + 0.5 * np.sin(groove_freq * 2.0 * math.pi)
    groove_band = _smoothstep(S * 0.125, S * 0.145, pr) * (1.0 - _smoothstep(r_disc - S * 0.015, r_disc, pr))

    # 各向异性双束对角高光（真实黑胶在射灯下的经典 X 蝴蝶反光）
    aniso1 = np.abs(np.cos(ang + 0.68)) ** 9.0
    aniso2 = np.abs(np.cos(ang - 0.85)) ** 18.0
    aniso = (aniso1 * 0.20 + aniso2 * 0.08) * groove_band

    disc = np.zeros((S, S, 4), dtype=np.float32)
    base_v = 0.075 + 0.025 * grooves * groove_band
    disc[..., 0] = np.clip(base_v * 0.95 + aniso * 0.82, 0.0, 1.0)
    disc[..., 1] = np.clip(base_v * 1.02 + aniso * 0.88, 0.0, 1.0)
    disc[..., 2] = np.clip(base_v * 1.18 + aniso * 1.00, 0.0, 1.0)
    disc[..., 3] = disc_mask * body_mask
    canvas = _alpha_over(canvas, disc)

    # 唱盘细金属内圈分隔环
    r_inner_bezel = S * 0.132
    bezel_ring = 1.0 - _smoothstep(S * 0.002, S * 0.006, np.abs(pr - r_inner_bezel))
    bezel = np.zeros((S, S, 4), dtype=np.float32)
    bezel[..., 0] = 0.34
    bezel[..., 1] = 0.42
    bezel[..., 2] = 0.56
    bezel[..., 3] = bezel_ring * 0.55
    canvas = _alpha_over(canvas, bezel)

    # 7. 中央 OLED 唱盘屏（深色玻璃圆盘）
    r_label = S * 0.128
    label_mask = 1.0 - _smoothstep(r_label - 1.5, r_label + 1.5, pr)
    lbl = np.zeros((S, S, 4), dtype=np.float32)
    l_grad = np.clip(1.0 - (pr / r_label) * 0.85, 0.0, 1.0)
    lbl[..., 0] = 0.05 + 0.04 * l_grad
    lbl[..., 1] = 0.07 + 0.05 * l_grad
    lbl[..., 2] = 0.12 + 0.08 * l_grad
    lbl[..., 3] = label_mask
    canvas = _alpha_over(canvas, lbl)

    # 8. 中央屏内 5 柱律动波形（左青 → 中靛 → 右琥珀，带柔和发光）
    img = _to_pil(canvas)
    wave_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    wdraw = ImageDraw.Draw(wave_layer)

    bar_heights = [0.052, 0.105, 0.148, 0.098, 0.058]
    bar_colors = [
        (56, 189, 248, 255),   # Cyan (Deck A)
        (78, 152, 250, 255),   # Sky-Blue
        (132, 134, 255, 255),  # Indigo Blend
        (246, 158, 42, 255),   # Warm Orange
        (251, 191, 36, 255),   # Amber Gold (Deck B)
    ]
    bar_w = int(round(S * 0.022))
    gap = int(round(S * 0.015))
    total_w = len(bar_heights) * bar_w + (len(bar_heights) - 1) * gap
    start_x = pcx - total_w * 0.5
    for i, (bh_f, col) in enumerate(zip(bar_heights, bar_colors)):
        bh = S * bh_f
        x0 = start_x + i * (bar_w + gap)
        y0 = pcy - bh * 0.5
        wdraw.rounded_rectangle(
            [x0, y0, x0 + bar_w, y0 + bh],
            radius=bar_w // 2,
            fill=col,
        )

    wave_glow = wave_layer.filter(ImageFilter.GaussianBlur(radius=S * 0.014))
    img = Image.alpha_composite(img, wave_glow)
    img = Image.alpha_composite(img, wave_layer)

    # 9. 右上角极简拉丝金属 DJ 唱臂（Tonearm，平滑二次贝塞尔弯管）+ Cue 青色状态灯
    arm_shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    arm_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(arm_shadow)
    adraw = ImageDraw.Draw(arm_layer)

    pivot = (cx + S * 0.245, cy - S * 0.228)
    elbow = (cx + S * 0.236, cy + S * 0.052)
    head_tip = (cx + S * 0.142, cy + S * 0.148)

    # 构造带圆滑倒角的唱臂路径点（直线段 + 肘部二次贝塞尔平滑过渡）
    def _lerp(p0: tuple[float, float], p1: tuple[float, float], t: float) -> tuple[float, float]:
        return (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)

    b0 = _lerp(elbow, pivot, 0.22)
    b1 = _lerp(elbow, head_tip, 0.42)
    arm_pts: list[tuple[float, float]] = [pivot]
    for k in range(25):
        t = k / 24.0
        omt = 1.0 - t
        arm_pts.append((
            omt * omt * b0[0] + 2 * omt * t * elbow[0] + t * t * b1[0],
            omt * omt * b0[1] + 2 * omt * t * elbow[1] + t * t * b1[1],
        ))
    arm_pts.append(head_tip)

    def _stroke_smooth(draw: ImageDraw.ImageDraw, pts: list[tuple[float, float]], width: float, fill: tuple[int, int, int, int]) -> None:
        r = width * 0.5
        for p0, p1 in zip(pts[:-1], pts[1:]):
            dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            steps = max(1, int(math.ceil(dist / max(1.0, r * 0.25))))
            for k in range(steps + 1):
                t = k / steps
                px = p0[0] + (p1[0] - p0[0]) * t
                py = p0[1] + (p1[1] - p0[1]) * t
                draw.ellipse([px - r, py - r, px + r, py + r], fill=fill)

    # 唱臂阴影
    off = S * 0.012
    _stroke_smooth(sdraw, [(x + off, y + off) for x, y in arm_pts], S * 0.025, (0, 0, 0, 150))
    pr_shad = S * 0.050
    sdraw.ellipse(
        [pivot[0] - pr_shad + off, pivot[1] - pr_shad + off, pivot[0] + pr_shad + off, pivot[1] + pr_shad + off],
        fill=(0, 0, 0, 150),
    )
    arm_shadow = arm_shadow.filter(ImageFilter.GaussianBlur(radius=S * 0.016))
    arm_shadow.putalpha(Image.fromarray(
        (np.asarray(arm_shadow.getchannel("A"), dtype=np.float32) * body_mask).astype(np.uint8), mode="L"
    ))
    img = Image.alpha_composite(img, arm_shadow)

    # 唱臂金属管（外暗边 + 主体银灰 + 顶部高光脊线）
    _stroke_smooth(adraw, arm_pts, S * 0.023, (124, 140, 168, 255))
    _stroke_smooth(adraw, arm_pts, S * 0.019, (186, 200, 224, 255))
    _stroke_smooth(
        adraw,
        [(x - S * 0.0025, y - S * 0.0015) for x, y in arm_pts],
        S * 0.007,
        (240, 246, 255, 225),
    )

    # 唱头（Headshell）
    hx, hy = head_tip
    vx, vy = head_tip[0] - b1[0], head_tip[1] - b1[1]
    vlen = math.hypot(vx, vy)
    ux, uy = vx / vlen, vy / vlen
    nx, ny = -uy, ux
    hl = S * 0.048
    hw = S * 0.021
    pts = [
        (hx - ux * hl * 0.32 + nx * hw, hy - uy * hl * 0.32 + ny * hw),
        (hx + ux * hl * 0.85 + nx * hw, hy + uy * hl * 0.85 + ny * hw),
        (hx + ux * hl * 0.85 - nx * hw, hy + uy * hl * 0.85 - ny * hw),
        (hx - ux * hl * 0.32 - nx * hw, hy - uy * hl * 0.32 - ny * hw),
    ]
    adraw.polygon(pts, fill=(36, 46, 66, 255))
    adraw.line(pts + [pts[0]], fill=(162, 182, 214, 240), width=int(round(S * 0.004)), joint="curve")
    # 唱头上的发光 Cue 指示条
    led_p0 = (hx + ux * hl * 0.38 + nx * hw * 0.45, hy + uy * hl * 0.38 + ny * hw * 0.45)
    led_p1 = (hx + ux * hl * 0.38 - nx * hw * 0.45, hy + uy * hl * 0.38 - ny * hw * 0.45)
    adraw.line([led_p0, led_p1], fill=(56, 189, 248, 255), width=int(round(S * 0.009)))

    # 唱臂基座（多层同心金属转轴）
    for rad_f, col in (
        (0.052, (30, 38, 56, 255)),
        (0.046, (108, 122, 148, 255)),
        (0.038, (46, 56, 78, 255)),
        (0.022, (206, 218, 238, 255)),
        (0.009, (56, 189, 248, 255)),
    ):
        rr = S * rad_f
        adraw.ellipse([pivot[0] - rr, pivot[1] - rr, pivot[0] + rr, pivot[1] + rr], fill=col)

    img = Image.alpha_composite(img, arm_layer)

    # 10. 最终 Lanczos 下采样到 1024x1024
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
