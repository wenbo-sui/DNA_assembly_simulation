"""从移动硬盘提取不同时间点油酸（脂肪酸）囊泡显微图像，完成检测、荧光筛选与粒径/数量统计。

对接 docs/VESICLE_METHOD_SHARE.md（配对透射 T + 荧光 F 图像：T 拟合圆边界，F score >= 0.5 筛选）
与 analysis/microscopy_data.py（导出整洁的囊泡表 vesicles 与含空视野的视野表 fields）。

覆盖移动硬盘 (/Volumes/VERBATIM HD) 上的三套时间序列数据集：
1. oleate_20261214_vortex (/Volumes/VERBATIM HD/wenbo/20261214)：
   多视野时间演化（5 min, 1 h, 2 h, 4 h, 8 h, 18 h, 24 h, 2 d, 4 d, 1 w；共 40 个视野，其中 2 h–24 h, 2 d, 1 w
   共 29 个视野为严格配对 T/F 图像，3–5 视野/时间点；1200×1200 @ 0.316 µm/px 与 2400×2400 @ 0.158 µm/px 统一
   映射至同一 379.2 × 379.2 µm 物理视场网格测量）。
2. oleate_20260923 (/Volumes/VERBATIM HD/heng/microscope/20260923 time evolution/vesicle)：
   方法文档基准配对 T/F 数据集（10 min, 1 h, 2 h, 4 h, 8 h, 18 h, 24 h；共 8 个配对视野，保留 10 min 空视野）。
3. oleate_20261112_t_only (/Volumes/VERBATIM HD/wenbo/20261112)：
   无荧光纯透射 T-only 时间序列（0 h, 30 min, 1 h, 1 h-redo, 2 h, 4 h, 8 h, 18 h, 24 h；导出高置信度 clear T rim
   统计并标注无荧光通道的假阳性/异质性局限）。

用法：
    /Users/tianlimin/anaconda3/bin/python analysis/extract_oleate_microscopy.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import (
    binary_closing,
    binary_erosion,
    gaussian_filter,
    map_coordinates,
    maximum_filter,
    zoom,
)

try:
    from PIL import Image, ImageDraw
    from skimage.feature import canny
    from skimage.measure import find_contours
    from skimage.transform import hough_circle
    import tifffile
except ImportError:  # 允许仅安装 numpy/scipy 的推断与单元测试环境导入纯数组荧光打分函数
    Image = ImageDraw = canny = find_contours = hough_circle = tifffile = None

ROOT = Path(__file__).resolve().parent.parent
CANONICAL_SIZE = 2400
CANONICAL_PX_UM = 0.158
F_SCORE_THRESHOLD = 0.5
# 2400×2400 基准分辨率下最小候选半径 r=6 px 对应的中心 70% 核心区独立原生像素数 π·(0.7·6)² ≈ 55.42；
# 对 2×2 合并采集的 1200×1200 图像，小半径候选 (r_native < 6 px) 按 √(N_CORE_REF / n_core_native) 保持同等统计显著性 (~2.97 SE)。
N_CORE_REF_PX = float(np.pi * (0.7 * 6.0) ** 2)
THETA = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
SIN = np.sin(THETA)
COS = np.cos(THETA)


def read_pixel_size_um(folder: Path, default: float = CANONICAL_PX_UM) -> float:
    metas = [p for p in folder.glob("*metadata.txt") if not p.name.startswith("._")]
    if not metas:
        return default
    txt = metas[0].read_text(encoding="utf-8", errors="ignore")
    m = re.search(r'"PixelSizeUm"\s*:\s*([0-9.]+)', txt)
    return float(m.group(1)) if m else default


def read_first_frame(folder: Path) -> np.ndarray:
    tifs = [p for p in sorted(folder.glob("*.tif")) if not p.name.startswith("._")]
    if not tifs:
        raise FileNotFoundError(f"未找到 TIFF 图像：{folder}")
    with tifffile.TiffFile(tifs[0]) as tf:
        arr = tf.pages[0].asarray().astype(np.float32)
    return arr[0] if arr.ndim > 2 else arr


def to_canonical_2400(arr: np.ndarray) -> tuple[np.ndarray, float]:
    """将 2×2 合并采集的 1200×1200 (0.316 µm/px) 图像三次样条重采样至 2400×2400 (0.158 µm/px) 标准物理视场网格。"""
    h, w = arr.shape
    if (h, w) == (CANONICAL_SIZE, CANONICAL_SIZE):
        return arr, 1.0
    scale = CANONICAL_SIZE / float(h)
    resized = zoom(arr, (CANONICAL_SIZE / h, CANONICAL_SIZE / w), order=3).astype(np.float32)
    return resized, scale


def _resize_2d(arr: np.ndarray, out_hw: tuple[int, int], order: int = 1) -> np.ndarray:
    h, w = arr.shape
    return zoom(arr, (out_hw[0] / h, out_hw[1] / w), order=order)


def prepare_t(arr_2400: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    small = _resize_2d(arr_2400, (300, 300), order=1)
    bg_small = gaussian_filter(small, sigma=35.0 / 8.0, mode="reflect")
    bg = _resize_2d(bg_small, (CANONICAL_SIZE, CANONICAL_SIZE), order=1)
    b = (arr_2400 - bg) / np.maximum(bg, 100.0)
    smooth = gaussian_filter(b, sigma=1.5, mode="reflect")

    fg = arr_2400 > (np.median(arr_2400) * 0.5)
    mask = binary_erosion(fg, structure=np.ones((101, 1), dtype=bool), border_value=0)
    mask = binary_erosion(mask, structure=np.ones((1, 101), dtype=bool), border_value=0)
    mask[:40, :] = False
    mask[-40:, :] = False
    mask[:, :40] = False
    mask[:, -40:] = False
    return b, smooth, mask


def _poly_area(pts_xy: np.ndarray) -> float:
    x, y = pts_xy[:, 0], pts_xy[:, 1]
    return float(0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def proposals(smooth: np.ndarray, mask: np.ndarray) -> list[tuple[float, float, float, float]]:
    found: list[tuple[float, float, float, float]] = []
    levels = [-0.04, -0.025, -0.015, -0.009, -0.005, -0.0025, 0.0025, 0.005, 0.009, 0.015, 0.025, 0.04]
    binaries = [((smooth < lv) if lv < 0 else (smooth > lv)) & mask for lv in levels]

    gray = np.clip(0.5 + smooth / 0.14, 0.0, 1.0)
    # cv2.Canny uses unnormalized 3x3 L1 Sobel (~4.5x larger magnitude than skimage normalized L2 Sobel)
    # and no extra Gaussian blur (smooth already has sigma=1.5).
    c_scale = 4.5 / 255.0
    for lo, hi in [(8 * c_scale, 20 * c_scale), (15 * c_scale, 35 * c_scale), (25 * c_scale, 60 * c_scale)]:
        edges = canny(gray, sigma=0.0, low_threshold=lo, high_threshold=hi)
        edges[~mask] = False
        binaries.append(binary_closing(edges, structure=np.ones((3, 3), dtype=bool)))

    for binary in binaries:
        padded = np.pad(binary.astype(np.uint8), 1, mode="constant", constant_values=0)
        for c_rc in find_contours(padded, 0.5):
            if len(c_rc) < 25:
                continue
            pts_xy = np.column_stack([c_rc[:, 1] - 1.0, c_rc[:, 0] - 1.0])
            area = _poly_area(pts_xy)
            if area < 80.0 or area > 320000.0:
                continue
            mean_xy = pts_xy.mean(axis=0)
            centered = pts_xy - mean_xy
            eigvals = np.linalg.eigvalsh((centered.T @ centered) / len(pts_xy))
            if eigvals[1] <= 1e-6 or float(np.sqrt(max(eigvals[0], 0.0) / eigvals[1])) < 0.72:
                continue
            u, v = centered[:, 0], centered[:, 1]
            sol, *_ = np.linalg.lstsq(np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)]), u * u + v * v, rcond=None)
            xc, yc = float(mean_xy[0] + sol[0]), float(mean_xy[1] + sol[1])
            r_sq = sol[0] ** 2 + sol[1] ** 2 + sol[2]
            if r_sq <= 0:
                continue
            r = float(np.sqrt(r_sq))
            if not (6.0 <= r <= 310.0):
                continue
            iy, ix = int(yc), int(xc)
            if not (0 <= iy < CANONICAL_SIZE and 0 <= ix < CANONICAL_SIZE and mask[iy, ix]):
                continue
            dist = np.hypot(pts_xy[:, 0] - xc, pts_xy[:, 1] - yc)
            error = float(np.median(np.abs(dist - r)) / r)
            coverage = area / (np.pi * r * r)
            if error > 0.13 or coverage < 0.70 or coverage > 1.15:
                continue
            found.append((xc, yc, r, error))

    unique: list[tuple[float, float, float, float]] = []
    for c in sorted(found, key=lambda q: q[3]):
        if any(
            np.hypot(c[0] - d[0], c[1] - d[1]) < max(3.0, 0.18 * c[2])
            and abs(c[2] - d[2]) < max(5.0, 0.2 * c[2])
            for d in unique
        ):
            continue
        unique.append(c)

    small = gray.reshape(1200, 2, 1200, 2).mean(axis=(1, 3))
    small = gaussian_filter(small, sigma=0.8, mode="reflect")
    edges_small = canny(small, sigma=0.0, low_threshold=8 * c_scale, high_threshold=20 * c_scale)
    edges_small[~mask[::2, ::2]] = False
    radii = np.arange(7, 72, 2)
    for start in range(0, len(radii), 8):
        rs = radii[start : start + 8]
        acc = hough_circle(edges_small, rs, normalize=True)
        for r_h, layer in zip(rs, acc):
            peaks = (layer == maximum_filter(layer, size=13)) & (layer > 0.32)
            ys, xs = np.where(peaks)
            order = np.argsort(layer[ys, xs])[::-1][:100]
            for j in order:
                x, y, rr = float(xs[j] * 2.0), float(ys[j] * 2.0), float(r_h * 2.0)
                if any(
                    np.hypot(x - c[0], y - c[1]) < max(5.0, 0.3 * rr)
                    and abs(rr - c[2]) < max(6.0, 0.3 * rr)
                    for c in unique
                ):
                    continue
                unique.append((x, y, rr, 0.1))

    # 第二级 600×600 圆 Hough 投票：补齐直径 45–96 µm (r_2400 ∈ [144, 304] px) 的巨型囊泡（邻接接触导致等值线不闭合时仍可检出）
    tiny = gray.reshape(600, 4, 600, 4).mean(axis=(1, 3))
    tiny = gaussian_filter(tiny, sigma=0.8, mode="reflect")
    edges_tiny = canny(tiny, sigma=0.0, low_threshold=8 * c_scale, high_threshold=20 * c_scale)
    edges_tiny[~mask[::4, ::4]] = False
    radii_giant = np.arange(36, 77, 2)
    for start in range(0, len(radii_giant), 8):
        rs = radii_giant[start : start + 8]
        acc = hough_circle(edges_tiny, rs, normalize=True)
        for r_h, layer in zip(rs, acc):
            peaks = (layer == maximum_filter(layer, size=13)) & (layer > 0.32)
            ys, xs = np.where(peaks)
            order = np.argsort(layer[ys, xs])[::-1][:20]
            for j in order:
                x, y, rr = float(xs[j] * 4.0), float(ys[j] * 4.0), float(r_h * 4.0)
                if any(
                    np.hypot(x - c[0], y - c[1]) < max(8.0, 0.3 * rr)
                    and abs(rr - c[2]) < max(10.0, 0.3 * rr)
                    for c in unique
                ):
                    continue
                unique.append((x, y, rr, 0.1))
    return unique


def evaluate_shifts(
    b: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    r: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """批量评估一组偏移圆心 (xs, ys) 在半径邻域的环向边缘响应。"""
    span = 14.0 if r >= 140.0 else 7.0
    radii = np.arange(max(4.0, r - span), r + span + 1.0, 0.5)  # [R]
    # coords shape: [M, R, 120]
    yy = ys[:, None, None] + radii[None, :, None] * SIN[None, None, :]
    xx = xs[:, None, None] + radii[None, :, None] * COS[None, None, :]
    vals = map_coordinates(b, [yy.ravel(), xx.ravel()], order=1).reshape(len(xs), len(radii), 120)
    diff = np.abs(vals[:, 6:, :] - vals[:, :-6, :])  # [M, R-6, 120]
    means = np.median(diff, axis=2)  # [M, R-6]
    ks = np.argmax(means, axis=1)  # [M]
    m_idx = np.arange(len(xs))
    strengths = means[m_idx, ks]
    signed = diff[m_idx, ks, :]  # [M, 120]
    thr_sup = np.maximum(0.0025, strengths[:, None] * 0.22)
    supports = np.mean(signed > thr_sup, axis=1)
    sectors = np.mean(signed.reshape(len(xs), 12, 10), axis=2)  # [M, 12]
    thr_cov = np.maximum(0.0025, strengths[:, None] * 0.20)
    coverages = np.mean(sectors > thr_cov, axis=1)
    best_rs = radii[ks] + 1.5
    return best_rs, strengths, supports, coverages


def score_candidates_native_f(
    raw_t: np.ndarray,
    raw_f: np.ndarray,
    candidates: list[dict],
    f_score_threshold: float = F_SCORE_THRESHOLD,
) -> tuple[np.ndarray, float, float]:
    """在未插值的原生荧光像素网格上估计 MAD 噪声并为候选圆打分。

    消除对 1200×1200 (Binning=2) 图像先做三次样条上采样导致的 ~13%–15% 高频噪声低估伪影，
    并对 r_native < 6 px（核心区独立像素数 < 55.4）的小候选按 √(N_CORE_REF_PX / n_core_native)
    维持与 2400×2400 基准完全一致的假阳性显著性水平 (~2.97 SE)。
    返回 (residual_native, noise_native, preview_high)。
    """
    fh, fw = raw_f.shape
    f_scale = CANONICAL_SIZE / float(fh)
    t_nat = raw_t if raw_t.shape == (fh, fw) else _resize_2d(raw_t, (fh, fw), order=1)
    fg_nat = t_nat > (np.median(t_nat) * 0.5)
    er_px = max(3, int(round(201.0 / f_scale)) | 1)
    valid = binary_erosion(fg_nat, structure=np.ones((er_px, 1), dtype=bool), border_value=0)
    valid = binary_erosion(valid, structure=np.ones((1, er_px), dtype=bool), border_value=0)
    if not np.any(valid):
        valid = np.ones_like(fg_nat, dtype=bool)

    f_small = _resize_2d(raw_f, (300, 300), order=1)
    bg_small = gaussian_filter(f_small, sigma=50.0 / 8.0, mode="reflect")
    bg = _resize_2d(bg_small, (fh, fw), order=1)
    residual = raw_f - bg
    med_valid = float(np.median(residual[valid]))
    noise = max(1.0, float(1.4826 * np.median(np.abs(residual[valid] - med_valid))))
    high = max(float(np.percentile(residual[valid], 99.9)), noise * 8.0)

    for c in candidates:
        xn, yn, rn = c["x"] / f_scale, c["y"] / f_scale, c["r"] / f_scale
        outer = rn + max(20.0 / f_scale, 0.9 * rn)
        inner = rn + max(8.0 / f_scale, 0.35 * rn)
        x0_i = max(0, int(xn - outer) - 1)
        x1_i = min(fw, int(xn + outer) + 2)
        y0_i = max(0, int(yn - outer) - 1)
        y1_i = min(fh, int(yn + outer) + 2)
        yy, xx = np.ogrid[y0_i:y1_i, x0_i:x1_i]
        rr2 = (xx - xn) ** 2 + (yy - yn) ** 2
        patch = residual[y0_i:y1_i, x0_i:x1_i]
        core = patch[rr2 <= (max(3.0 / f_scale, 0.7 * rn)) ** 2]
        annulus = patch[(rr2 >= inner**2) & (rr2 <= outer**2)]
        if len(core) == 0 or len(annulus) == 0:
            c["f_score"] = float("nan")
            c["f_threshold_eff"] = round(f_score_threshold, 4)
            c["f_selected"] = False
            continue
        f_val = (float(np.median(core)) - float(np.median(annulus))) / noise
        f_thr = f_score_threshold * max(1.0, float(np.sqrt(N_CORE_REF_PX / max(len(core), 1))))
        c["f_score"] = round(f_val, 4)
        c["f_threshold_eff"] = round(f_thr, 4)
        c["f_selected"] = bool(f_val >= f_thr)
    return residual, noise, high


def detect_and_score_field(task: dict) -> dict:
    """单视野检测（可选配对荧光打分），用于多进程并行。"""
    t_folder = Path(task["t_folder"])
    f_folder = Path(task["f_folder"]) if task.get("f_folder") else None

    raw_orig = read_first_frame(t_folder)
    px_um_orig = read_pixel_size_um(t_folder)
    t_2400, scale = to_canonical_2400(raw_orig)
    eff_px_um = px_um_orig / scale

    raw_b, smooth_b, mask = prepare_t(t_2400)
    # Background 3-px radial step median absolute difference (shot-noise baseline)
    step3_valid = mask[:, 3:] & mask[:, :-3]
    mad_rad = float(np.median(np.abs(smooth_b[:, 3:] - smooth_b[:, :-3])[step3_valid])) if np.any(step3_valid) else 0.0
    noise_floor = 2.4 * mad_rad

    props = proposals(smooth_b, mask)

    candidates = []
    cross_dx = np.array([0.0, 0.0, 0.0, -2.0, 2.0])
    cross_dy = np.array([0.0, -2.0, 2.0, 0.0, 0.0])

    for x0, y0, r0, error in props:
        rs0, st0, sp0, cv0 = evaluate_shifts(smooth_b, np.array([x0]), np.array([y0]), r0)
        rr, strength, support, coverage = float(rs0[0]), float(st0[0]), float(sp0[0]), float(cv0[0])
        min_str = max(0.0035 if rr >= 15.0 else 0.005, noise_floor)
        if strength < min_str or support < 0.64 or coverage < 0.75:
            continue

        rs_c, st_c, sp_c, cv_c = evaluate_shifts(smooth_b, x0 + cross_dx, y0 + cross_dy, rr)
        scores = np.where(cv_c >= 0.75, st_c * sp_c, -1.0)
        bi = int(np.argmax(scores))
        x, y, r = float(x0 + cross_dx[bi]), float(y0 + cross_dy[bi]), float(rs_c[bi])
        strength, support, coverage = float(st_c[bi]), float(sp_c[bi]), float(cv_c[bi])
        best_score = float(scores[bi])

        if r >= 15.0:
            steps = (8.0, 4.0, 2.0) if r >= 140.0 else (4.0, 2.0)
            for step in steps:
                offs = np.array([-2 * step, -step, 0.0, step, 2 * step]) if step >= 4.0 else np.array([-step, 0.0, step])
                gx, gy = np.meshgrid(x + offs, y + offs, indexing="ij")
                gx_f, gy_f = gx.ravel(), gy.ravel()
                rs_g, st_g, sp_g, cv_g = evaluate_shifts(smooth_b, gx_f, gy_f, r)
                sc_g = np.where(cv_g >= 0.75, st_g * sp_g, -1.0)
                gi = int(np.argmax(sc_g))
                if float(sc_g[gi]) > best_score:
                    best_score = float(sc_g[gi])
                    x, y, r = float(gx_f[gi]), float(gy_f[gi]), float(rs_g[gi])
                    strength, support, coverage = float(st_g[gi]), float(sp_g[gi]), float(cv_g[gi])

        if r < 6.0:
            continue
        xs_chk = np.clip((x + (r + 4.0) * COS).astype(int), 0, CANONICAL_SIZE - 1)
        ys_chk = np.clip((y + (r + 4.0) * SIN).astype(int), 0, CANONICAL_SIZE - 1)
        if not np.all(mask[ys_chk, xs_chk]):
            continue
        candidates.append(
            dict(x=x, y=y, r=r, strength=strength, support=support, coverage=coverage, shape_error=error)
        )

    kept = []
    for c in sorted(candidates, key=lambda c: c["r"], reverse=True):
        if any(
            np.hypot(c["x"] - d["x"], c["y"] - d["y"]) < max(0.5 * d["r"], d["r"] - 0.45 * c["r"])
            for d in kept
        ):
            continue
        kept.append(c)

    kept.sort(key=lambda c: (int(c["y"] // 300), c["x"]))
    for i, c in enumerate(kept, 1):
        c["id"] = i
        c["status"] = (
            "clear T rim"
            if c["support"] >= 0.80 and c["coverage"] >= 0.92 and c["r"] >= 10.0
            else "T candidate - review"
        )
        c["pixel_size_um_orig"] = px_um_orig
        c["pixel_size_um_canonical"] = eff_px_um
        c["diameter_um"] = float(2.0 * c["r"] * eff_px_um)
        c["f_score"] = None
        c["f_threshold_eff"] = None
        c["f_selected"] = False

    f_gray_preview = None
    if f_folder is not None and f_folder.exists():
        f_orig = read_first_frame(f_folder)
        fh, fw = f_orig.shape
        residual, _, high = score_candidates_native_f(raw_orig, f_orig, kept, F_SCORE_THRESHOLD)
        res_preview = (
            residual
            if (fh, fw) == (CANONICAL_SIZE, CANONICAL_SIZE)
            else _resize_2d(residual, (CANONICAL_SIZE, CANONICAL_SIZE), order=1)
        )
        f_gray_preview = np.uint8(np.clip(res_preview / high, 0.0, 1.0) ** 0.65 * 255)

    # Save optional small thumbnail overlay (500x500) for visual QC montage
    thumb_path = task.get("thumb_path")
    if thumb_path:
        t_u8 = np.uint8(np.clip(0.5 + raw_b / 0.14, 0.0, 1.0) * 255)
        rgb = np.stack([t_u8, t_u8, t_u8], axis=-1)
        if f_gray_preview is not None:
            rgb[:, :, 1] = np.clip(rgb[:, :, 1].astype(np.int32) + (f_gray_preview.astype(np.int32) * 3) // 5, 0, 255).astype(np.uint8)
        im = Image.fromarray(rgb)
        draw = ImageDraw.Draw(im)
        for c in kept:
            if f_folder is not None:
                if c["f_selected"]:
                    x, y, r = c["x"], c["y"], c["r"]
                    draw.ellipse((x - r, y - r, x + r, y + r), outline=(40, 255, 110), width=4)
            else:
                if c["status"] == "clear T rim":
                    x, y, r = c["x"], c["y"], c["r"]
                    draw.ellipse((x - r, y - r, x + r, y + r), outline=(60, 235, 255), width=4)
        thumb = im.resize((500, 500), Image.Resampling.BILINEAR)
        td = ImageDraw.Draw(thumb)
        td.rectangle([0, 0, 500, 28], fill=(15, 20, 30))
        if f_folder is not None:
            n_sel = sum(1 for c in kept if c["f_selected"])
            label = f"{task['time_label']} / {task['field']} | F_sel: n={n_sel} (T={len(kept)})"
        else:
            n_clr = sum(1 for c in kept if c["status"] == "clear T rim")
            label = f"{task['time_label']} / {task['field']} [T-only] | clear={n_clr} (T={len(kept)})"
        td.text((8, 7), label, fill=(255, 255, 255))
        Path(thumb_path).parent.mkdir(parents=True, exist_ok=True)
        thumb.save(thumb_path, quality=90)

    return {
        "experiment": task["experiment"],
        "time_label": task["time_label"],
        "t_s": task["t_s"],
        "field": task["field"],
        "paired_f": f_folder is not None,
        "orig_shape": list(raw_orig.shape),
        "orig_pixel_size_um": px_um_orig,
        "candidates": kept,
        "thumb_path": thumb_path,
    }


def extract_20260923(drive_root: Path, processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """提取 20260923 配对 T/F 基准数据集（保留 10 min 空视野）。"""
    ves_root = drive_root / "heng/microscope/20260923 time evolution/vesicle"
    sel_csv = ves_root / "vesicle_review_t_only/selected_f0p5/selected_candidates.csv"
    df_raw = pd.read_csv(sel_csv)

    time_map = {
        "10min": 600.0,
        "1h t": 3600.0,
        "2h t": 7200.0,
        "4h t": 14400.0,
        "8h t": 28800.0,
        "18h t": 64800.0,
        "24h t": 86400.0,
        "24h té": 86400.0,
    }
    field_rows = [
        {"experiment": "oleate_20260923", "t_s": t_s, "field": img_name}
        for img_name, t_s in time_map.items()
    ]
    fields_df = pd.DataFrame(field_rows)

    ves_rows = []
    for _, r in df_raw.iterrows():
        img = str(r["image"])
        if img not in time_map:
            continue
        ves_rows.append(
            {
                "experiment": "oleate_20260923",
                "t_s": time_map[img],
                "field": img,
                "diameter_um": float(r["diameter_um"]),
                "aspect_ratio": 1.0,
                "f_score": float(r["f_score"]),
                "t_rim_quality": str(r["t_rim_quality"]),
            }
        )
    ves_cols = ["experiment", "t_s", "field", "diameter_um", "aspect_ratio", "f_score", "t_rim_quality"]
    ves_df = pd.DataFrame(ves_rows, columns=ves_cols)
    ves_df.to_csv(processed_dir / "oleate_20260923_vesicles.csv", index=False)
    fields_df.to_csv(processed_dir / "oleate_20260923_fields.csv", index=False)
    return ves_df, fields_df


def build_20261214_tasks(drive_root: Path, thumb_dir: Path) -> list[dict]:
    w1214 = drive_root / "wenbo/20261214"
    spec = [
        ("1.vesicle votrex time-5min", "5min", 300.0),
        ("2.vesicle votrex time-1h", "1h", 3600.0),
        ("3.vesicle votrex time-2h", "2h", 7200.0),
        ("4.vesicle votrex time-4h", "4h", 14400.0),
        ("5.vesicle votrex time-8h", "8h", 28800.0),
        ("6.vesicle votrex time-18h", "18h", 64800.0),
        ("7.vesicle votrex time-24h", "24h", 86400.0),
        ("8.vesicle votrex time-2d", "48h", 172800.0),
        ("9.vesicle votrex time-4d", "96h", 345600.0),
        ("10.vesicle votrex time-1w", "168h", 604800.0),
    ]
    tasks = []
    for folder_name, label, t_s in spec:
        sub = w1214 / folder_name
        if not sub.exists():
            continue
        entries = sorted([d.name for d in sub.iterdir() if d.is_dir() and not d.name.startswith("._")])
        t_entries = [e for e in entries if e.endswith("t")]
        if t_entries:
            for te in t_entries:
                prefix = te[:-1]
                fe = prefix + "f"
                f_path = (sub / fe) if (sub / fe).exists() else None
                thumb = str(thumb_dir / f"1214_{int(t_s):07d}_{prefix}.jpg")
                tasks.append(
                    {
                        "experiment": "oleate_20261214",
                        "time_label": label,
                        "t_s": t_s,
                        "field": f"{label}_{prefix}",
                        "t_folder": str(sub / te),
                        "f_folder": str(f_path) if f_path else None,
                        "thumb_path": thumb,
                    }
                )
        else:
            for e in entries:
                thumb = str(thumb_dir / f"1214_{int(t_s):07d}_{e}.jpg") if e == "1" else None
                tasks.append(
                    {
                        "experiment": "oleate_20261214",
                        "time_label": label,
                        "t_s": t_s,
                        "field": f"{label}_{e}",
                        "t_folder": str(sub / e),
                        "f_folder": None,
                        "thumb_path": thumb,
                    }
                )
    return tasks


def extract_20261112(drive_root: Path, processed_dir: Path, max_workers: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """整合 20261112 纯脂肪酸 T-only 数据集（复用已有 JSON 并补齐 wenbo/20261112 中的 1h-redo 与 24h）。"""
    review_dir = drive_root / "heng/microscope/20260923 time evolution/vesicle/fatty_acid_20261112_review"
    w1112 = drive_root / "wenbo/20261112"

    standard_times = [
        ("0h", 0.0, ["1", "2", "3", "4", "5"]),
        ("30 min", 1800.0, ["1", "2", "3", "4"]),
        ("1h", 3600.0, ["1", "2", "3", "4"]),
        ("1h-redo", 3600.0, ["1", "2", "3", "4"]),
        ("2h", 7200.0, ["1", "2", "3", "4", "5", "6", "7"]),
        ("4h", 14400.0, ["1", "2", "3", "4", "5", "6"]),
        ("8h", 28800.0, ["1", "2", "3", "4", "5"]),
        ("18h", 64800.0, ["1", "2", "3", "4", "5"]),
        ("24h", 86400.0, ["1", "2", "3", "4", "5"]),
    ]

    field_rows = []
    ves_rows = []
    missing_tasks = []

    for t_folder_name, t_s, f_list in standard_times:
        exp_id = "oleate_20261112_1h_redo" if t_folder_name == "1h-redo" else "oleate_20261112_t_only"
        for fn in f_list:
            field_id = f"{t_folder_name}_{fn}"
            field_rows.append({"experiment": exp_id, "t_s": t_s, "field": field_id, "time_label": t_folder_name})
            slug = f"{t_folder_name.replace(' ', '_')}__{fn}"
            det_json = review_dir / f"{slug}_detections.json"
            if det_json.exists():
                cands = json.loads(det_json.read_text())
                for c in cands:
                    if c.get("status") == "clear T rim":
                        px = float(c.get("pixel_size_um", CANONICAL_PX_UM))
                        ves_rows.append(
                            {
                                "experiment": exp_id,
                                "t_s": t_s,
                                "field": field_id,
                                "time_label": t_folder_name,
                                "diameter_um": float(2.0 * c["r"] * px),
                                "aspect_ratio": 1.0,
                                "t_rim_quality": "clear T rim",
                            }
                        )
            else:
                missing_tasks.append(
                    {
                        "experiment": exp_id,
                        "time_label": t_folder_name,
                        "t_s": t_s,
                        "field": field_id,
                        "t_folder": str(w1112 / t_folder_name / fn),
                        "f_folder": None,
                        "thumb_path": None,
                    }
                )

    if missing_tasks:
        print(f"[20261112] 并行检测 {len(missing_tasks)} 个新增视野 (1h-redo, 24h)...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(detect_and_score_field, t) for t in missing_tasks]
            for fut in as_completed(futs):
                res = fut.result()
                for c in res["candidates"]:
                    if c["status"] == "clear T rim":
                        ves_rows.append(
                            {
                                "experiment": res["experiment"],
                                "t_s": res["t_s"],
                                "field": res["field"],
                                "time_label": res["time_label"],
                                "diameter_um": c["diameter_um"],
                                "aspect_ratio": 1.0,
                                "t_rim_quality": "clear T rim",
                            }
                        )

    fields_df = pd.DataFrame(field_rows, columns=["experiment", "t_s", "field", "time_label"])
    ves_df = pd.DataFrame(
        ves_rows,
        columns=["experiment", "t_s", "field", "time_label", "diameter_um", "aspect_ratio", "t_rim_quality"],
    )
    ves_df.to_csv(processed_dir / "oleate_20261112_clear_t_vesicles.csv", index=False)
    fields_df.to_csv(processed_dir / "oleate_20261112_fields.csv", index=False)
    return ves_df, fields_df


def summarize_dataset(ves_df: pd.DataFrame, fields_df: pd.DataFrame, exp_filter: str | None = None) -> pd.DataFrame:
    summary_cols = [
        "experiment",
        "t_s",
        "t_h",
        "n_fields",
        "n_vesicles",
        "mean_count_per_field",
        "sd_count_per_field",
        "field_counts",
        "mean_diameter_um",
        "sd_diameter_um",
        "median_diameter_um",
        "iqr_q1_um",
        "iqr_q3_um",
    ]
    if len(fields_df) == 0 or "experiment" not in fields_df.columns:
        return pd.DataFrame(columns=summary_cols)
    if len(ves_df) == 0 or not {"experiment", "t_s", "field", "diameter_um"}.issubset(ves_df.columns):
        v_clean = pd.DataFrame(columns=["experiment", "t_s", "field", "diameter_um"])
    else:
        v_clean = ves_df
    f_sub = fields_df if exp_filter is None else fields_df[fields_df.experiment == exp_filter]
    v_sub = v_clean if exp_filter is None else v_clean[v_clean.experiment == exp_filter]
    rows = []
    for (exp, t_s), fg in f_sub.groupby(["experiment", "t_s"], sort=True):
        vg = v_sub[(v_sub.experiment == exp) & (v_sub.t_s == t_s)]
        per_field = vg.groupby("field").size()
        field_counts = [int(per_field.get(f, 0)) for f in fg.field]
        diams = vg["diameter_um"].to_numpy() if len(vg) > 0 else np.array([])
        rows.append(
            {
                "experiment": exp,
                "t_s": float(t_s),
                "t_h": round(float(t_s) / 3600.0, 4),
                "n_fields": len(fg),
                "n_vesicles": len(vg),
                "mean_count_per_field": round(float(np.mean(field_counts)), 2),
                "sd_count_per_field": round(float(np.std(field_counts, ddof=1)), 2) if len(field_counts) > 1 else 0.0,
                "field_counts": str(field_counts),
                "mean_diameter_um": round(float(np.mean(diams)), 3) if len(diams) else np.nan,
                "sd_diameter_um": round(float(np.std(diams, ddof=1)), 3) if len(diams) > 1 else np.nan,
                "median_diameter_um": round(float(np.median(diams)), 3) if len(diams) else np.nan,
                "iqr_q1_um": round(float(np.percentile(diams, 25)), 3) if len(diams) else np.nan,
                "iqr_q3_um": round(float(np.percentile(diams, 75)), 3) if len(diams) else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=summary_cols)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", type=Path, default=Path("/Volumes/VERBATIM HD"))
    ap.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "oleate_microscopy_fit")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    args.processed.mkdir(parents=True, exist_ok=True)
    thumb_dir = args.out / "qc_thumbs_20261214"
    thumb_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("1) 提取 20260923 配对 T/F 数据集...", flush=True)
    v0923, f0923 = extract_20260923(args.drive, args.processed)
    s0923 = summarize_dataset(v0923, f0923)
    print(s0923.to_string(index=False), "\n", flush=True)

    print("2) 并行检测与荧光打分 20261214 多视野涡旋时间序列...", flush=True)
    tasks_1214 = build_20261214_tasks(args.drive, thumb_dir)
    results_1214 = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(detect_and_score_field, t): t["field"] for t in tasks_1214}
        for fut in as_completed(futs):
            res = fut.result()
            results_1214.append(res)
            n_f = sum(1 for c in res["candidates"] if c.get("f_selected"))
            n_clr = sum(1 for c in res["candidates"] if c["status"] == "clear T rim")
            print(
                f"  完成 {res['field']:10s} (paired_f={str(res['paired_f']):5s}, shape={res['orig_shape']}) "
                f"-> T={len(res['candidates']):3d}, clear_T={n_clr:3d}, F_sel={n_f:3d}",
                flush=True,
            )

    results_1214.sort(key=lambda r: (r["t_s"], r["field"]))

    # Assemble 20261214 all candidates and paired T/F tables
    all_cand_rows = []
    tf_field_rows = []
    tf_ves_rows = []
    for res in results_1214:
        for c in res["candidates"]:
            all_cand_rows.append(
                {
                    "experiment": res["experiment"],
                    "time_label": res["time_label"],
                    "t_s": res["t_s"],
                    "field": res["field"],
                    "paired_f": res["paired_f"],
                    "id": c["id"],
                    "center_x_2400": round(c["x"], 2),
                    "center_y_2400": round(c["y"], 2),
                    "radius_2400": round(c["r"], 2),
                    "diameter_um": round(c["diameter_um"], 4),
                    "t_rim_quality": c["status"],
                    "f_score": c["f_score"],
                    "f_threshold_eff": c["f_threshold_eff"],
                    "f_selected": c["f_selected"],
                }
            )
        if res["paired_f"]:
            tf_field_rows.append({"experiment": "oleate_20261214_tf", "t_s": res["t_s"], "field": res["field"]})
            for c in res["candidates"]:
                if c.get("f_selected"):
                    tf_ves_rows.append(
                        {
                            "experiment": "oleate_20261214_tf",
                            "t_s": res["t_s"],
                            "field": res["field"],
                            "diameter_um": c["diameter_um"],
                            "aspect_ratio": 1.0,
                            "f_score": c["f_score"],
                            "t_rim_quality": c["status"],
                        }
                    )

    all_cand_cols = [
        "experiment",
        "time_label",
        "t_s",
        "field",
        "paired_f",
        "id",
        "center_x_2400",
        "center_y_2400",
        "radius_2400",
        "diameter_um",
        "t_rim_quality",
        "f_score",
        "f_threshold_eff",
        "f_selected",
    ]
    pd.DataFrame(all_cand_rows, columns=all_cand_cols).to_csv(
        args.processed / "oleate_20261214_all_candidates.csv", index=False
    )
    v1214_tf = pd.DataFrame(
        tf_ves_rows,
        columns=["experiment", "t_s", "field", "diameter_um", "aspect_ratio", "f_score", "t_rim_quality"],
    )
    f1214_tf = pd.DataFrame(tf_field_rows, columns=["experiment", "t_s", "field"])
    v1214_tf.to_csv(args.processed / "oleate_20261214_tf_vesicles.csv", index=False)
    f1214_tf.to_csv(args.processed / "oleate_20261214_tf_fields.csv", index=False)

    # Assemble QC montage of 20261214 overlays (field 1 per time point + full 29 paired T/F fields)
    thumbs_f1 = sorted(thumb_dir.glob("1214_*_1.jpg"))
    if thumbs_f1:
        ims = [Image.open(p) for p in thumbs_f1]
        cols = 5
        rows_n = (len(ims) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * 500, rows_n * 500), (15, 20, 30))
        for idx, im in enumerate(ims):
            canvas.paste(im, ((idx % cols) * 500, (idx // cols) * 500))
        canvas.save(args.out / "20261214_detection_qc_montage.jpg", quality=92)

    thumbs_tf = [Path(r["thumb_path"]) for r in results_1214 if r["paired_f"] and r.get("thumb_path")]
    if thumbs_tf:
        ims_tf = [Image.open(p) for p in thumbs_tf if p.exists()]
        cols = 6
        rows_n = (len(ims_tf) + cols - 1) // cols
        canvas_tf = Image.new("RGB", (cols * 500, rows_n * 500), (15, 20, 30))
        for idx, im in enumerate(ims_tf):
            canvas_tf.paste(im, ((idx % cols) * 500, (idx // cols) * 500))
        canvas_tf.save(args.out / "20261214_all_tf_fields_qc_montage.jpg", quality=90)

    s1214 = summarize_dataset(v1214_tf, f1214_tf)
    print("\n=== 20261214 配对 T/F (F>=0.5) 统计汇总 ===")
    print(s1214.to_string(index=False), "\n", flush=True)

    print("3) 整合 20261112 纯脂肪酸 T-only (clear T rim) 数据集...", flush=True)
    v1112, f1112 = extract_20261112(args.drive, args.processed, max_workers=args.workers)
    s1112 = summarize_dataset(v1112, f1112)
    print("\n=== 20261112 T-only (clear T rim) 统计汇总 ===")
    print(s1112.to_string(index=False), "\n", flush=True)

    summary_all = pd.concat([s0923, s1214, s1112], ignore_index=True)
    summary_all.to_csv(args.processed / "oleate_time_series_summary.csv", index=False)
    print(f"全部显微图像提取与统计完成，耗时 {time.time() - t0:.1f}s，输出至 {args.processed}")


if __name__ == "__main__":
    main()
