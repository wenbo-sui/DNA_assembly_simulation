"""油酸囊泡–DNA 纳米管共组装的配对透射/荧光（T/F）显微观测模型。

对接 docs/VESICLE_METHOD_SHARE.md（0.158 µm/pixel，T 图拟合圆直径，F 图评分腔内荧光）与
observables/microscopy.py（球柱体等效投影直径与长宽比）。

文献依据：
1. Jahnke et al. (Göpfrich Group), Nat. Chem. 14, 1262–1269 (2022), doi:10.1038/s41557-022-01001-3
   （囊泡内 DNA 纳米管纤维成像与管长受限形态响应）。
2. Rothemund et al., J. Am. Chem. Soc. 126, 16344–16352 (2004), doi:10.1021/ja044319l
   （DAE-E 纳米管持久长度 ~4 µm，光学显微可分辨单根亮纤维的衍射极限阈值 ~0.3 µm）。
3. Knowles et al., PNAS 108, 14746–14751 (2011), doi:10.1073/pnas.1105555108
   （微腔体积 V ∝ d³ 标度下的随机成核阳性率 S 型曲线）。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from observables.microscopy import projected_size
from plugins.dna_nanotube.physics import OMEGA_MM_PER_UM3, tiles_to_length_um
from plugins.membrane.physics import reduced_volume


def vesicle_coassembly_metrics(
    born: Array,
    area_um2: Array,
    vol_um3: Array,
    monomers: Array,
    tubes: Array,
    c0_dna_mM: float | Array,
    tile_length_um: float | Array,
    tiles_per_ring: float | Array,
    det_d_min_um: float | Array = 1.0,
    det_d_width_um: float | Array = 0.15,
    min_visible_tube_um: float | Array = 0.30,
) -> dict[str, Array]:
    """将单囊泡混合模拟输出映射为 T/F 显微镜可观测特征字典。

    输入数组形状（N 为样本囊泡数，S 为观测时间点数，K 为单囊泡纳米管槽位数）：
        born:     [N, S] bool
        area_um2: [N, S] µm²
        vol_um3:  [N, S] µm³
        monomers: [N, S] int64
        tubes:    [N, S, K] int64
    """
    safe_area = jnp.maximum(area_um2, 1e-12)
    safe_vol = jnp.maximum(vol_um3, 1e-15)
    nu = jnp.clip(reduced_volume(safe_area, safe_vol), 1e-6, 1.0 - 1e-6)
    d_eq, aspect_mem = projected_size(safe_area, nu)

    tube_lengths = tiles_to_length_um(tubes.astype(jnp.float64), tile_length_um, tiles_per_ring)
    max_tube_um = jnp.max(tube_lengths, axis=-1)
    total_tube_um = jnp.sum(tube_lengths, axis=-1)
    n_active_tubes = jnp.sum(tubes > 0, axis=-1)

    # 若最长刚性管超过等体积球直径（L_max > d_eq），支架效应使囊泡呈现至少 L_max/d_eq 的表观长宽比
    scaffold_ar = jnp.where(d_eq > 0.0, max_tube_um / jnp.maximum(d_eq, 1e-12), 1.0)
    aspect_eff = jnp.maximum(aspect_mem, scaffold_ar)

    poly_tiles = jnp.sum(tubes, axis=-1).astype(jnp.float64)
    mono_tiles = monomers.astype(jnp.float64)
    total_tiles = mono_tiles + poly_tiles
    poly_fraction = jnp.where(total_tiles > 0.0, poly_tiles / jnp.maximum(total_tiles, 1.0), 0.0)

    # 表观内腔总 DNA 浓度与体相初始浓度之比：M2 恒围绕 1 涨落，M1 捕获长管时可在小/中囊泡显著 > 1
    expected_equi_tiles = OMEGA_MM_PER_UM3 * safe_vol * jnp.maximum(c0_dna_mM, 1e-30)
    enrichment_ratio = jnp.where(born, total_tiles / jnp.maximum(expected_equi_tiles, 1e-12), 0.0)

    # 光学显微镜检测权重与可见纳米管纤维判据（衍射极限 ~0.30 µm ≈ 2 px @ 0.158 µm/px）
    p_det_ves = jnp.where(born, jax.nn.sigmoid((d_eq - det_d_min_um) / det_d_width_um), 0.0)
    has_any_tube = born & (n_active_tubes > 0)
    has_visible_tube = born & (max_tube_um >= min_visible_tube_um)

    # 腔内荧光空间异质性（纤维峰值对比度 C_fib = 1 + 纤维局域像素线密度 / 弥散单体背景）
    psf_area_um2 = 0.30 * jnp.maximum(max_tube_um, 0.30)
    ves_proj_area = 0.25 * jnp.pi * jnp.maximum(d_eq, 0.30) ** 2
    bg_density = mono_tiles / ves_proj_area
    fib_density = jnp.max(tubes, axis=-1).astype(jnp.float64) / psf_area_um2
    filament_contrast = jnp.where(
        born,
        1.0 + fib_density / jnp.maximum(bg_density + 5.0 / ves_proj_area, 1e-12),
        0.0,
    )

    return {
        "born": born,
        "diameter_um": jnp.where(born, d_eq, 0.0),
        "aspect_ratio": jnp.where(born, aspect_eff, 1.0),
        "volume_um3": jnp.where(born, vol_um3, 0.0),
        "monomer_tiles": jnp.where(born, mono_tiles, 0.0),
        "polymer_tiles": jnp.where(born, poly_tiles, 0.0),
        "total_tiles": jnp.where(born, total_tiles, 0.0),
        "poly_fraction": jnp.where(born, poly_fraction, 0.0),
        "tube_count": jnp.where(born, n_active_tubes, 0),
        "max_tube_um": jnp.where(born, max_tube_um, 0.0),
        "total_tube_um": jnp.where(born, total_tube_um, 0.0),
        "enrichment_ratio": enrichment_ratio,
        "p_detect": p_det_ves,
        "has_any_tube": has_any_tube,
        "has_visible_tube": has_visible_tube,
        "filament_contrast": filament_contrast,
    }


def summarize_by_time_and_size(
    metrics: dict[str, Array],
    save_ts_s: np.ndarray,
    size_bins_um: tuple[float, ...] = (1.0, 1.8, 2.8, 10.0),
) -> list[dict[str, float]]:
    """按观测时间点汇总显微镜可检测囊泡群体的机制判别统计量。"""
    born = np.asarray(metrics["born"])
    p_det = np.asarray(metrics["p_detect"])
    diam = np.asarray(metrics["diameter_um"])
    ar = np.asarray(metrics["aspect_ratio"])
    tot_tiles = np.asarray(metrics["total_tiles"])
    enrich = np.asarray(metrics["enrichment_ratio"])
    vis = np.asarray(metrics["has_visible_tube"]).astype(np.float64)
    n_tubes = np.asarray(metrics["tube_count"]).astype(np.float64)
    max_l = np.asarray(metrics["max_tube_um"])
    contrast = np.asarray(metrics["filament_contrast"])

    rows: list[dict[str, float]] = []
    for s_idx, t_s in enumerate(save_ts_s):
        w = p_det[:, s_idx]
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            rows.append({
                "t_s": float(t_s),
                "t_min": float(t_s / 60.0),
                "born_fraction": float(np.mean(born[:, s_idx])),
                "detected_weight": 0.0,
                "mean_diameter_um": 0.0,
                "visible_tube_fraction": 0.0,
                "mean_tubes_per_vesicle": 0.0,
                "mean_max_tube_um_given_vis": 0.0,
                "superconcentrated_fraction_gt1p5x": 0.0,
                "enrichment_fano": 0.0,
                "elongated_vesicle_fraction_ar_gt1p2": 0.0,
                "mean_filament_contrast": 0.0,
            })
            continue

        w_norm = w / w_sum
        vis_s = vis[:, s_idx]
        vis_w = w * vis_s
        vis_w_sum = float(np.sum(vis_w))
        mean_l_vis = float(np.sum(vis_w * max_l[:, s_idx]) / vis_w_sum) if vis_w_sum > 1e-12 else 0.0

        mean_tot = float(np.sum(w_norm * tot_tiles[:, s_idx]))
        var_tot = float(np.sum(w_norm * (tot_tiles[:, s_idx] - mean_tot) ** 2))
        fano_tiles = var_tot / max(mean_tot, 1e-12)

        row: dict[str, float] = {
            "t_s": float(t_s),
            "t_min": float(t_s / 60.0),
            "born_fraction": float(np.mean(born[:, s_idx])),
            "detected_weight": w_sum / born.shape[0],
            "mean_diameter_um": float(np.sum(w_norm * diam[:, s_idx])),
            "visible_tube_fraction": float(np.sum(w_norm * vis_s)),
            "mean_tubes_per_vesicle": float(np.sum(w_norm * n_tubes[:, s_idx])),
            "mean_max_tube_um_given_vis": mean_l_vis,
            "superconcentrated_fraction_gt1p5x": float(np.sum(w_norm * (enrich[:, s_idx] > 1.5))),
            "tiles_fano_factor": fano_tiles,
            "elongated_vesicle_fraction_ar_gt1p2": float(np.sum(w_norm * (ar[:, s_idx] > 1.2))),
            "mean_filament_contrast": float(np.sum(w_norm * contrast[:, s_idx])),
        }

        for b_i in range(len(size_bins_um) - 1):
            lo, hi = size_bins_um[b_i], size_bins_um[b_i + 1]
            in_bin = born[:, s_idx] & (diam[:, s_idx] >= lo) & (diam[:, s_idx] < hi)
            key_name = f"vis_frac_{lo:.1f}_{hi:.1f}um"
            row[key_name] = float(np.mean(vis_s[in_bin])) if np.any(in_bin) else float("nan")
        rows.append(row)
    return rows
