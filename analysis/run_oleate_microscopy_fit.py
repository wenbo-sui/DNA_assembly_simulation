"""真实油酸囊泡时间序列显微数据的 ODE 参数推断、机制模型比较与可辨识性分析。

在统一的分格多项分布（粒径分布）+ 泊松分布（单视野囊泡计数）似然下，对比六类嵌套与对照机理模型：
  - M1_de_novo_no_fusion         : 精简 3 变量油酸自发成囊 + 胶束扩膜生长 ODE（k_fuse = 0, k_agg = 0，6 参数）
  - M2_de_novo_smoluchowski      : 精简 3 变量自发成囊 + 扩膜生长 + Smoluchowski 等渗碰撞融合 ODE（7 参数）
  - M3_full_6state_de_novo       : 完整 6 变量自发成囊 ODE（含开放双层片闭合速率 k_close 与渗透态，8 参数）
  - M4_de_novo_size_selective_agg: 组合式 3 变量自发成囊 + 扩膜生长 + 大粒径优先絮凝/沉降脱悬 ODE（k_fuse = 0，7 参数）
  - M5_de_novo_fusion_and_agg    : 组合式 3 变量自发成囊 + 扩膜生长 + Smoluchowski 融合 + 大粒径优先脱悬 ODE（8 参数）
  - M6_preformed_growth_fission  : 分档群体预存囊泡扩膜生长 + 二分裂 ODE（SectionalMicelleIncorporation + BinaryFission，5 参数）

对每套真实配对 T/F 显微数据集执行：
  1. 准随机多起点全局筛选 + L-BFGS-B（JAX 反向传播精确伴随梯度）MAP 与 MLE 优化（嵌套模型含边界嵌套起点）；
  2. AIC / BIC 模型选择与权重计算；
  3. 最优机理模型的 Laplace 近似与一维 Profile Likelihood 95% 置信区间分析；
  4. 导出各时间点视野计数、检测囊泡均径与粒径分布直方图的模型预测与实测对比表。

用法：
    poetry run python analysis/run_oleate_microscopy_fit.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.fit import CHI2_1_95, Z_BOUND, FitResult, Fitter, _minimize, classify_profile  # noqa: E402
from analysis.microscopy_data import to_counts  # noqa: E402
from analysis.problem import InferenceProblem  # noqa: E402


def build_candidate_configs(
    base_de_novo: dict,
    exp_id: str,
    times_s: list[float],
) -> dict[str, dict]:
    """构建在完全相同观测网格 (diameter_edges_um, aspect_edges, outlier_fraction) 下的六个候选推断配置。"""
    t_max_h = max(times_s) / 3600.0
    t_end_h = max(24.0, float(np.ceil(t_max_h * 1.05)))

    obs_proc = next(p for p in base_de_novo["processes"] if isinstance(p, dict))
    d_edges = obs_proc["config"]["diameter_edges_um"]
    a_edges = obs_proc["config"]["aspect_edges"]

    obs_block = {
        "microscopy": {
            "kind": "microscopy",
            "prob": "obs/micro_prob",
            "count": "obs/micro_count",
            "times": {"values": [float(t) for t in times_s], "unit": "s"},
            "outlier_fraction": 0.01,
        }
    }

    # M1: 精简 3 变量自发成囊 + 扩膜生长（无融合 k_fuse = 0）
    m1_model = copy.deepcopy(base_de_novo)
    m1_model["time"] = {"t_end": {"value": t_end_h, "unit": "h"}, "n_points": 193}
    m1_model["params"]["k_fuse"] = {
        "value": 0.0,
        "unit": "1/(M*s)",
        "source": "literature",
        "ref": "无碰撞融合对照极限 (k_fuse = 0)",
    }
    cfg_m1 = {
        "model": m1_model,
        "experiments": [{"id": exp_id, "role": "fit"}],
        "observations": copy.deepcopy(obs_block),
        "fit": ["k_nuc_v", "k_mat", "k_inc", "d0_ves", "sigma_ln_d", "field_volume"],
    }

    # M2: 默认精简 3 变量自发成囊 + 扩膜生长 + Smoluchowski 碰撞融合
    m2_model = copy.deepcopy(base_de_novo)
    m2_model["time"] = {"t_end": {"value": t_end_h, "unit": "h"}, "n_points": 193}
    cfg_m2 = {
        "model": m2_model,
        "experiments": [{"id": exp_id, "role": "fit"}],
        "observations": copy.deepcopy(obs_block),
        "fit": ["k_nuc_v", "k_mat", "k_inc", "k_fuse", "d0_ves", "sigma_ln_d", "field_volume"],
    }

    # M3: 完整 6 变量自发成囊（含开放双层片闭合速率 k_close 与渗透水/溶质状态）
    m3_model = copy.deepcopy(base_de_novo)
    m3_model["time"] = {"t_end": {"value": t_end_h, "unit": "h"}, "n_points": 193}
    m3_model["processes"][0] = "plugins.membrane.process:DeNovoVesiculation"
    m3_model["state"].update(
        {
            "env/bilayer_lipid": {"value": 0.0, "unit": "mM"},
            "ves/volume_frac": {"value": 0.0, "unit": "mL/L"},
            "ves/solute_total": {"value": 0.0, "unit": "uM"},
        }
    )
    m3_model["params"].update(
        {
            "k_close": {
                "value": 2.0e-3,
                "unit": "1/s",
                "source": "estimate",
                "ref": "Leng, Egelhaaf & Cates, Biophys. J. 85, 1624–1646 (2003)（开放双层片闭合成囊速率）",
                "prior": {"dist": "lognormal", "median": 2.0e-3, "sigma_log10": 1.5},
            },
            "P_f": {
                "value": 30.0,
                "unit": "um/s",
                "source": "literature",
                "ref": "Sacerdote & Szostak, PNAS 102, 6004–6008 (2005)",
            },
            "P_s": {
                "value": 0.0,
                "unit": "um/s",
                "source": "literature",
                "ref": "Sacerdote & Szostak, PNAS 102, 6004–6008 (2005)",
            },
            "v_w": {
                "value": 1.8e-5,
                "unit": "m**3/mol",
                "source": "literature",
                "ref": "室温液态水偏摩尔体积",
            },
            "c_out": {
                "value": 240.0,
                "unit": "mM",
                "source": "literature",
                "ref": "TANa 等渗缓冲液总渗透浓度",
            },
        }
    )
    cfg_m3 = {
        "model": m3_model,
        "experiments": [{"id": exp_id, "role": "fit"}],
        "observations": copy.deepcopy(obs_block),
        "fit": ["k_nuc_v", "k_mat", "k_close", "k_inc", "k_fuse", "d0_ves", "sigma_ln_d", "field_volume"],
    }

    # M4: 组合式自发成囊 + 扩膜生长 + Stokes/DLVO 大粒径优先絮凝/沉降脱悬（k_fuse = 0，与 M2 同为 7 参数直接头对头对比）
    k_agg_param = {
        "value": 1.5e-6,
        "unit": "1/s",
        "source": "estimate",
        "ref": "Stokes 重力沉降与高盐表面积成正比絮凝脱悬速率 (Lee, Chen & Gieseke 1984; Pratsinis 1988)",
        "prior": {"dist": "lognormal", "median": 1.5e-6, "sigma_log10": 2.0},
    }
    m4_agg = copy.deepcopy(m1_model)
    m4_agg["processes"].insert(1, "plugins.membrane.process:SizeSelectiveAggregation")
    m4_agg["state"]["env/aggregated_lipid"] = {"value": 0.0, "unit": "mM"}
    m4_agg["params"]["k_agg"] = copy.deepcopy(k_agg_param)
    cfg_m4 = {
        "model": m4_agg,
        "experiments": [{"id": exp_id, "role": "fit"}],
        "observations": copy.deepcopy(obs_block),
        "fit": ["k_nuc_v", "k_mat", "k_inc", "k_agg", "d0_ves", "sigma_ln_d", "field_volume"],
    }

    # M5: 组合式自发成囊 + 扩膜生长 + Smoluchowski 碰撞融合 + 大粒径优先絮凝/沉降脱悬（严格嵌套 M2 与 M4，8 参数）
    m5_both = copy.deepcopy(m2_model)
    m5_both["processes"].insert(1, "plugins.membrane.process:SizeSelectiveAggregation")
    m5_both["state"]["env/aggregated_lipid"] = {"value": 0.0, "unit": "mM"}
    m5_both["params"]["k_agg"] = copy.deepcopy(k_agg_param)
    cfg_m5 = {
        "model": m5_both,
        "experiments": [{"id": exp_id, "role": "fit"}],
        "observations": copy.deepcopy(obs_block),
        "fit": ["k_nuc_v", "k_mat", "k_inc", "k_fuse", "k_agg", "d0_ves", "sigma_ln_d", "field_volume"],
    }

    # M6: 分档群体预存种子囊泡扩膜生长 + 二分裂 (configs/microscopy_oleate.json 同构物理)
    sec_base = json.loads((ROOT / "configs" / "microscopy_oleate.json").read_text())
    m6_model = copy.deepcopy(sec_base)
    m6_model["time"] = {"t_end": {"value": t_end_h, "unit": "h"}, "n_points": 193}
    m6_model["solver"] = {"method": "Tsit5", "rtol": 1e-9, "atol": 1e-13, "max_steps": 40000}
    m6_model["state"]["env/micelle_lipid"] = {"value": 4.5, "unit": "mM"}
    m6_model["initializers"][0]["args"].update(
        {
            "median_diameter_nm": 1200,
            "sigma_ln_diameter": 0.55,
            "lipid_mM": 0.5,
        }
    )
    for p in m6_model["processes"]:
        if isinstance(p, dict) and p.get("spec") == "observables.microscopy:Microscopy":
            p["config"] = {"diameter_edges_um": d_edges, "aspect_edges": a_edges}
    m6_model["params"]["k_inc"]["value"] = 3.0e-5
    m6_model["params"]["k_inc"]["prior"] = {"dist": "lognormal", "median": 3.0e-5, "sigma_log10": 1.8}
    m6_model["params"]["f_max"]["value"] = 1.0e-4
    m6_model["params"]["f_max"]["prior"] = {"dist": "lognormal", "median": 1.0e-4, "sigma_log10": 1.8}
    m6_model["params"]["det_d_min"]["value"] = 2.0
    m6_model["params"]["det_d_width"]["value"] = 0.25
    m6_model["params"]["meas_sigma_d"]["value"] = 0.08
    m6_model["params"]["field_volume"] = copy.deepcopy(base_de_novo["params"]["field_volume"])
    cfg_m6 = {
        "model": m6_model,
        "experiments": [{"id": exp_id, "role": "fit"}],
        "observations": copy.deepcopy(obs_block),
        "fit": ["k_inc", "f_max", "nu_c", "fission_asymmetry", "field_volume"],
    }

    return {
        "M1_de_novo_no_fusion": cfg_m1,
        "M2_de_novo_smoluchowski": cfg_m2,
        "M3_full_6state_de_novo": cfg_m3,
        "M4_de_novo_size_selective_agg": cfg_m4,
        "M5_de_novo_fusion_and_agg": cfg_m5,
        "M6_preformed_growth_fission": cfg_m6,
    }


def global_multistart_fit(
    prob: InferenceProblem,
    fitter: Fitter,
    n_screen: int = 64,
    n_local: int = 5,
    nested_sources: list[dict[str, float]] | dict[str, float] | None = None,
    seed: int = 2026,
) -> tuple[FitResult, FitResult]:
    """Sobol 准随机全局初筛 + 多起点 L-BFGS-B MAP 与 MLE 优化（支持一个或多个嵌套父模型热启动）。"""
    dim = len(prob.fit_names)
    sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
    m_pow = int(np.ceil(np.log2(max(n_screen, 8))))
    u = sampler.random_base2(m=m_pow)[:n_screen]
    candidates_z = [np.zeros(dim, dtype=np.float64)]
    candidates_z.extend((u * 4.4 - 2.2))  # 覆盖先验 [-2.2σ, +2.2σ]

    if nested_sources is None:
        src_list: list[dict[str, float]] = []
    elif isinstance(nested_sources, dict):
        src_list = [nested_sources]
    else:
        src_list = list(nested_sources)

    nested_candidates: list[np.ndarray] = []
    for nested_from in src_list:
        z_base = np.zeros(dim, dtype=np.float64)
        missing_idx = []
        for i, t in enumerate(prob.transforms):
            if t.name in nested_from:
                val = nested_from[t.name]
                if t.kind == "uniform":
                    eps = 1e-4 * (t.b - t.a)
                    val = float(np.clip(val, t.a + eps, t.b - eps))
                else:
                    val = max(val, 1e-30)
                z_base[i] = float(np.clip(t.to_z(val), -Z_BOUND + 0.05, Z_BOUND - 0.05))
            else:
                missing_idx.append(i)
        if not missing_idx:
            candidates_z.append(z_base)
            nested_candidates.append(z_base)
        else:
            for extra_z in (-7.2, -1.0, 1.4):
                z_try = z_base.copy()
                for i in missing_idx:
                    z_try[i] = extra_z
                candidates_z.append(z_try)
                nested_candidates.append(z_try)

    eval_post = jax.jit(lambda z_arr, d: prob.neg_log_post_z(z_arr, d))
    data = prob.data_arrays
    scored: list[tuple[float, np.ndarray]] = []
    for z in candidates_z:
        try:
            v = float(eval_post(jnp.asarray(z), data))
            if np.isfinite(v):
                scored.append((v, z))
        except Exception:
            continue

    scored.sort(key=lambda pair: pair[0])
    # 选取彼此欧氏距离不小于 0.6 的前 n_local 个代表性起点 + 全部嵌套边界/内部起点
    selected_starts: list[np.ndarray] = list(nested_candidates)

    for _, z in scored:
        if len(selected_starts) >= len(nested_candidates) + n_local:
            break
        if all(np.linalg.norm(z - s) >= 0.6 for s in selected_starts):
            selected_starts.append(z)
    if not selected_starts:
        selected_starts = [np.zeros(dim, dtype=np.float64)]

    best_map: FitResult | None = None
    best_mle: FitResult | None = None
    n_nested = len(nested_candidates)
    for idx, z0 in enumerate(selected_starts):
        t0 = time.time()
        m_res = fitter.map(z0)
        if best_map is None or m_res.objective < best_map.objective:
            best_map = m_res
        mle_res = fitter.mle(m_res.z)
        if best_mle is None or mle_res.objective < best_mle.objective:
            best_mle = mle_res
        # 对退化边界起点 (-7.2) 直接补跑一次纯 MLE（防止对数正态先验把趋零嵌套参数拉离边界）
        if idx < n_nested and np.min(z0) <= -7.0:
            mle_direct = fitter.mle(z0)
            if mle_direct.objective < best_mle.objective:
                best_mle = mle_direct
        print(
            f"    起点 {idx+1}/{len(selected_starts)} -> MAP={m_res.objective:.2f}, "
            f"MLE_NLL={best_mle.objective:.2f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
    assert best_map is not None and best_mle is not None
    return best_map, best_mle


def adaptive_profile_scan(
    fitter: Fitter,
    mle: FitResult,
    index: int,
    sd_z: float,
    target_delta: float = 4.6,
    max_ext_steps: int = 6,
) -> dict[str, np.ndarray]:
    """按参数局部曲率自适应缩放并在未越过 χ²₁ 阈值时向外延展的一维 Profile Likelihood 扫描。

    同时解决固定 [0.6, 2.2] 网格的两端失真：
      1. 对高曲率参数（如 sd_z ~ 0.02–0.05 的 k_inc、field_volume），在 ±(0.35..3.0)·sd_z 内加密采样，
         避免一步跨出 Δ ~ 40 导致 95% 置信区间线性插值严重失真；
      2. 对非对称或趋零渐近尾（如 k_mat → 0 或 k_fuse 高值平坦区），自动热启动向外几何延展直至
         2·ΔNLL >= target_delta、触及 ±Z_BOUND 物理边界或确认平坦渐近线。
    """
    z_hat = float(mle.z[index])
    s = float(np.clip(sd_z, 0.02, 0.75))
    lo_lim = -Z_BOUND + 1e-3 - z_hat
    hi_lim = Z_BOUND - 1e-3 - z_hat
    raw_offs = s * np.array([-3.0, -2.0, -1.3, -0.75, -0.35, 0.0, 0.35, 0.75, 1.3, 2.0, 3.0])
    raw_offs = np.clip(raw_offs, lo_lim, hi_lim)
    offsets = np.unique(np.round(raw_offs, 8))
    if not np.any(np.isclose(offsets, 0.0)):
        offsets = np.sort(np.append(offsets, 0.0))

    prof = fitter.profile(mle, index, offsets)
    offs_list = prof["offsets_z"].tolist()
    theta_list = prof["theta"].tolist()
    delta_list = prof["delta"].tolist()
    others_list = [row.copy() for row in prof["z_others"]]

    t_tr = fitter.problem.transforms[index]

    # 向左（负方向）与向右（正方向）自适应延展未越过 χ²₁ 阈值的一侧
    for sign in (-1.0, 1.0):
        bound_off = lo_lim if sign < 0 else hi_lim
        for _ in range(max_ext_steps):
            idx_edge = int(np.argmin(offs_list) if sign < 0 else np.argmax(offs_list))
            cur_off = offs_list[idx_edge]
            cur_delta = delta_list[idx_edge]
            if cur_delta >= target_delta or abs(bound_off - cur_off) <= 0.02:
                break
            # 若已充分远离中心 (|off| >= 2.4) 且最近一步几乎不再上升 (< 5e-3)，说明已达真实渐近平台
            if len(offs_list) >= 3 and abs(cur_off) >= 2.4:
                sorted_pairs = sorted(zip(offs_list, delta_list), key=lambda p: p[0])
                d_adj = (
                    abs(sorted_pairs[0][1] - sorted_pairs[1][1])
                    if sign < 0
                    else abs(sorted_pairs[-1][1] - sorted_pairs[-2][1])
                )
                if d_adj < 5e-3 and cur_delta < CHI2_1_95 - 0.05:
                    break

            step = max(abs(cur_off) * 0.65, 0.35)
            next_off = float(np.clip(cur_off + sign * step, lo_lim, hi_lim))
            if abs(next_off - cur_off) <= 0.015:
                break
            z_start = others_list[idx_edge].copy()
            z_fixed = z_hat + next_off
            z_start[index] = z_fixed
            z_opt, nll, *_ = _minimize(fitter.vg_lik, z_start, fixed={index: z_fixed})
            offs_list.append(next_off)
            theta_list.append(float(t_tr.to_theta(z_fixed)))
            delta_list.append(float(2.0 * (nll - mle.objective)))
            others_list.append(z_opt)

    order = np.argsort(offs_list)
    return {
        "offsets_z": np.asarray(offs_list, dtype=np.float64)[order],
        "theta": np.asarray(theta_list, dtype=np.float64)[order],
        "delta": np.asarray(delta_list, dtype=np.float64)[order],
        "z_others": np.asarray(others_list, dtype=np.float64)[order],
    }


def extract_trajectory_and_comparison(
    prob: InferenceProblem,
    theta: dict[str, float],
    ves_df: pd.DataFrame,
    fields_df: pd.DataFrame,
    d_edges: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """生成连续时间轨迹表、观测时间点对比表与各时间点粒径分布直方图对比表。"""
    exp = prob.experiments[0]
    d_centers = np.sqrt(d_edges[:-1] * d_edges[1:])  # 对数分格几何中心

    # 1. 密集连续轨迹
    t_dense = np.linspace(0.0, float(exp.model.ts[-1]), 241)
    theta_jax = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in theta.items()}
    dense_fields = exp.model.simulate(theta_jax, jnp.asarray(t_dense))
    dense_prob = np.asarray(dense_fields["obs/micro_prob"])
    dense_count = np.asarray(dense_fields["obs/micro_count"])
    if "obs/micro_mean_diameter_um" in dense_fields:
        dense_mean_d = np.asarray(dense_fields["obs/micro_mean_diameter_um"])
    else:
        dense_mean_d = dense_prob @ d_centers

    dense_rows = []
    for i, t_s in enumerate(t_dense):
        row = {
            "t_s": float(t_s),
            "t_h": float(t_s / 3600.0),
            "pred_count_per_field": float(dense_count[i]),
            "pred_mean_diameter_um": float(dense_mean_d[i]),
        }
        if "env/micelle_lipid" in dense_fields:
            row["micelle_mM"] = float(dense_fields["env/micelle_lipid"][i])
        if "ves/membrane_lipid" in dense_fields:
            row["ves_lipid_mM"] = float(dense_fields["ves/membrane_lipid"][i])
        if "env/aggregated_lipid" in dense_fields:
            row["agg_lipid_mM"] = float(dense_fields["env/aggregated_lipid"][i])
        if "ves/conc" in dense_fields:
            row["ves_conc_pM"] = float(dense_fields["ves/conc"][i])
        dense_rows.append(row)

    # 2. 实验时间点逐点对比 + 粒径分格分布对比（必须包含 t=0 积分起点再取各观测时刻索引）
    obs_times = prob.obs_times["microscopy"]
    sim_ts = np.unique(np.concatenate([np.array([0.0]), obs_times]))
    idx_obs = np.searchsorted(sim_ts, obs_times)
    sim_fields = exp.model.simulate(theta_jax, jnp.asarray(sim_ts))
    obs_fields = {k: v[idx_obs] for k, v in sim_fields.items()}
    obs_prob = np.asarray(prob.microscopy_cell_probs("microscopy", obs_fields["obs/micro_prob"]))
    obs_count = np.asarray(obs_fields["obs/micro_count"])
    if "obs/micro_mean_diameter_um" in obs_fields:
        obs_mean_d = np.asarray(obs_fields["obs/micro_mean_diameter_um"])
    else:
        obs_mean_d = np.asarray(obs_fields["obs/micro_prob"]) @ d_centers

    point_rows = []
    hist_rows = []
    v_win = ves_df[(ves_df.diameter_um >= d_edges[0]) & (ves_df.diameter_um < d_edges[-1])]
    for k, t_s in enumerate(obs_times):
        fg = fields_df[np.isclose(fields_df.t_s, t_s)]
        vg = v_win[np.isclose(v_win.t_s, t_s)]
        per_field = vg.groupby("field").size()
        f_counts = [int(per_field.get(f, 0)) for f in fg.field]
        diams = vg["diameter_um"].to_numpy() if len(vg) else np.array([])
        point_rows.append(
            {
                "t_s": float(t_s),
                "t_h": float(t_s / 3600.0),
                "n_fields": len(fg),
                "obs_total_vesicles_in_window": len(vg),
                "obs_count_mean": float(np.mean(f_counts)),
                "obs_count_sd": float(np.std(f_counts, ddof=1)) if len(f_counts) > 1 else np.nan,
                "pred_count_mean": float(obs_count[k]),
                "obs_diameter_mean_um": float(np.mean(diams)) if len(diams) else np.nan,
                "obs_diameter_median_um": float(np.median(diams)) if len(diams) else np.nan,
                "obs_diameter_sd_um": float(np.std(diams, ddof=1)) if len(diams) > 1 else np.nan,
                "pred_diameter_mean_um": float(obs_mean_d[k]),
            }
        )
        emp_hist, _ = np.histogram(diams, bins=d_edges)
        n_tot = len(diams)
        for b_i in range(len(d_edges) - 1):
            hist_rows.append(
                {
                    "t_s": float(t_s),
                    "t_h": float(t_s / 3600.0),
                    "bin_index": b_i,
                    "d_low_um": float(d_edges[b_i]),
                    "d_high_um": float(d_edges[b_i + 1]),
                    "d_center_um": float(d_centers[b_i]),
                    "obs_count": int(emp_hist[b_i]),
                    "obs_prob": float(emp_hist[b_i] / n_tot) if n_tot > 0 else np.nan,
                    "pred_prob": float(obs_prob[k, b_i]),
                    "pred_expected_count": float(obs_count[k] * len(fg) * obs_prob[k, b_i]),
                }
            )
    return pd.DataFrame(dense_rows), pd.DataFrame(point_rows), pd.DataFrame(hist_rows)


def fit_one_dataset(
    exp_id: str,
    ves_df: pd.DataFrame,
    fields_df: pd.DataFrame,
    base_de_novo: dict,
    out_dir: Path,
    n_screen: int = 64,
    n_local: int = 5,
    run_profiles: bool = True,
) -> dict:
    print(f"\n============================================================", flush=True)
    print(f"开始拟合数据集：{exp_id}（视野数={len(fields_df)}，总囊泡数={len(ves_df)}）", flush=True)
    print(f"============================================================", flush=True)

    obs_proc = next(p for p in base_de_novo["processes"] if isinstance(p, dict))
    d_edges = np.asarray(obs_proc["config"]["diameter_edges_um"], dtype=np.float64)
    a_edges = obs_proc["config"]["aspect_edges"]
    times_s = sorted(fields_df["t_s"].unique().tolist())

    counts_df = to_counts(ves_df, fields_df, d_edges.tolist(), a_edges)
    counts_df.to_csv(out_dir / f"{exp_id}_counts.csv", index=False)

    candidates = build_candidate_configs(base_de_novo, exp_id, times_s)
    model_results: dict[str, dict] = {}
    problems: dict[str, InferenceProblem] = {}
    fitters: dict[str, Fitter] = {}

    for m_name, cfg in candidates.items():
        print(f"\n--- 候选模型：{m_name} (k={len(cfg['fit'])}) ---", flush=True)
        prob = InferenceProblem(cfg)
        prob.set_data(counts_df)
        fitter = Fitter(prob)
        problems[m_name] = prob
        fitters[m_name] = fitter

        nested_srcs: list[dict[str, float]] = []
        if m_name in ("M2_de_novo_smoluchowski", "M4_de_novo_size_selective_agg") and "M1_de_novo_no_fusion" in model_results:
            nested_srcs.append(model_results["M1_de_novo_no_fusion"]["mle_theta"])
        elif m_name == "M3_full_6state_de_novo" and "M2_de_novo_smoluchowski" in model_results:
            nested_srcs.append(model_results["M2_de_novo_smoluchowski"]["mle_theta"])
        elif m_name == "M5_de_novo_fusion_and_agg":
            for parent in ("M2_de_novo_smoluchowski", "M4_de_novo_size_selective_agg"):
                if parent in model_results:
                    nested_srcs.append(model_results[parent]["mle_theta"])
            if "M2_de_novo_smoluchowski" in model_results and "M4_de_novo_size_selective_agg" in model_results:
                m2_th = model_results["M2_de_novo_smoluchowski"]["mle_theta"]
                m4_th = model_results["M4_de_novo_size_selective_agg"]["mle_theta"]
                nested_srcs.append({**m4_th, "k_fuse": max(m2_th["k_fuse"], 1e-8)})

        map_res, mle_res = global_multistart_fit(
            prob, fitter, n_screen=n_screen, n_local=n_local, nested_sources=nested_srcs or None
        )
        n_obs = prob.n_observations("fit")
        k_params = len(prob.fit_names)
        aic = 2.0 * mle_res.objective + 2.0 * k_params
        bic = 2.0 * mle_res.objective + k_params * float(np.log(max(n_obs, 1)))

        # 换算一套更直观的展示单位（例如 k_fuse: M^-1 s^-1，field_volume: nL）
        units_internal = prob.experiments[0].model.param_units
        display_mle = {}
        for p_name, val in mle_res.theta.items():
            if p_name == "k_fuse" and units_internal[p_name] == "1/(pM*s)":
                display_mle["k_fuse_M_inv_s_inv"] = val * 1e12
            elif p_name == "field_volume" and units_internal[p_name] == "m**3":
                display_mle["field_volume_nL"] = val * 1e12
            display_mle[f"{p_name} ({units_internal[p_name]})"] = val

        model_results[m_name] = {
            "k": k_params,
            "n_obs": n_obs,
            "nll_mle": mle_res.objective,
            "nlp_map": map_res.objective,
            "aic": aic,
            "bic": bic,
            "converged_mle": mle_res.success,
            "mle_z": mle_res.z.tolist(),
            "map_z": map_res.z.tolist(),
            "mle_theta": mle_res.theta,
            "map_theta": map_res.theta,
            "display_mle": display_mle,
        }
        print(
            f"  [{m_name}] NLL={mle_res.objective:.2f} | AIC={aic:.2f} | BIC={bic:.2f} | "
            f"MLE={json.dumps({k: round(v, 4) if abs(v)>=1e-2 else float(f'{v:.3e}') for k, v in display_mle.items()})}",
            flush=True,
        )

        # 每个模型都导出点预测以便对比绘图
        dense_df, pts_df, hist_df = extract_trajectory_and_comparison(prob, mle_res.theta, ves_df, fields_df, d_edges)
        dense_df.to_csv(out_dir / f"{exp_id}_{m_name}_trajectory.csv", index=False)
        pts_df.to_csv(out_dir / f"{exp_id}_{m_name}_timepoints.csv", index=False)
        hist_df.to_csv(out_dir / f"{exp_id}_{m_name}_histograms.csv", index=False)

    # 计算 AIC 与 BIC 权重
    names = list(model_results.keys())
    min_aic = min(model_results[m]["aic"] for m in names)
    min_bic = min(model_results[m]["bic"] for m in names)
    w_aic = np.exp(-0.5 * np.array([model_results[m]["aic"] - min_aic for m in names]))
    w_aic /= w_aic.sum()
    w_bic = np.exp(-0.5 * np.array([model_results[m]["bic"] - min_bic for m in names]))
    w_bic /= w_bic.sum()
    for i, m in enumerate(names):
        model_results[m]["delta_aic"] = model_results[m]["aic"] - min_aic
        model_results[m]["aic_weight"] = float(w_aic[i])
        model_results[m]["delta_bic"] = model_results[m]["bic"] - min_bic
        model_results[m]["bic_weight"] = float(w_bic[i])

    best_bic_model = min(names, key=lambda m: model_results[m]["bic"])
    best_aic_model = min(names, key=lambda m: model_results[m]["aic"])
    print(f"\n>>> [{exp_id}] AIC 最优：{best_aic_model} | BIC 最优：{best_bic_model}", flush=True)

    # 对 BIC 最优模型执行 Laplace + Profile Likelihood 可辨识性分析
    target_m = best_bic_model if best_bic_model in problems else "M2_de_novo_smoluchowski"
    prob_best = problems[target_m]
    fitter_best = fitters[target_m]
    best_info = model_results[target_m]
    lap = fitter_best.laplace(np.asarray(best_info["map_z"]))

    profiles_out = {}
    ident_rows = []
    if run_profiles:
        print(f"\n--- 对 {target_m} 执行一维 Profile Likelihood 可辨识性扫描 ---", flush=True)
        mle_fit_obj = FitResult(
            z=np.asarray(best_info["mle_z"]),
            theta=best_info["mle_theta"],
            objective=best_info["nll_mle"],
            success=best_info["converged_mle"],
            n_eval=0,
            message="global_best_mle",
        )
        units_internal = prob_best.experiments[0].model.param_units
        for i, tr in enumerate(prob_best.transforms):
            t0 = time.time()
            prof = adaptive_profile_scan(fitter_best, mle_fit_obj, i, float(lap["sd_z"][i]))
            if float(np.min(prof["delta"])) < -0.05:
                j_best = int(np.argmin(prof["delta"]))
                polished = fitter_best.mle(prof["z_others"][j_best])
                if polished.objective < mle_fit_obj.objective:
                    mle_fit_obj = polished
                    best_info["nll_mle"] = polished.objective
                    best_info["mle_z"] = polished.z.tolist()
                    best_info["mle_theta"] = polished.theta
                    best_info["aic"] = 2.0 * polished.objective + 2.0 * best_info["k"]
                    best_info["bic"] = 2.0 * polished.objective + best_info["k"] * float(np.log(max(best_info["n_obs"], 1)))
                    disp = {}
                    for p_name, val in polished.theta.items():
                        if p_name == "k_fuse" and units_internal[p_name] == "1/(pM*s)":
                            disp["k_fuse_M_inv_s_inv"] = val * 1e12
                        elif p_name == "field_volume" and units_internal[p_name] == "m**3":
                            disp["field_volume_nL"] = val * 1e12
                        disp[f"{p_name} ({units_internal[p_name]})"] = val
                    best_info["display_mle"] = disp
                    d_df, p_df, h_df = extract_trajectory_and_comparison(prob_best, polished.theta, ves_df, fields_df, d_edges)
                    d_df.to_csv(out_dir / f"{exp_id}_{target_m}_trajectory.csv", index=False)
                    p_df.to_csv(out_dir / f"{exp_id}_{target_m}_timepoints.csv", index=False)
                    h_df.to_csv(out_dir / f"{exp_id}_{target_m}_histograms.csv", index=False)
                    prof = adaptive_profile_scan(fitter_best, mle_fit_obj, i, float(lap["sd_z"][i]))
            idf = classify_profile(tr.name, prof)
            profiles_out[tr.name] = {
                "theta": prof["theta"].tolist(),
                "delta": prof["delta"].tolist(),
            }
            ident_rows.append(
                {
                    "param": tr.name,
                    "internal_unit": units_internal[tr.name],
                    "mle": best_info["mle_theta"][tr.name],
                    "map": best_info["map_theta"][tr.name],
                    "laplace_sd_z": float(lap["sd_z"][i]),
                    "status": idf.status,
                    "ci95_low": idf.ci_low,
                    "ci95_high": idf.ci_high,
                    "notes": idf.notes,
                }
            )
            print(
                f"  profile {tr.name:14s}: status={idf.status:28s} "
                f"MLE={best_info['mle_theta'][tr.name]:.4g} CI=[{idf.ci_low}, {idf.ci_high}] ({time.time()-t0:.1f}s)",
                flush=True,
            )

        min_aic = min(model_results[m]["aic"] for m in names)
        min_bic = min(model_results[m]["bic"] for m in names)
        w_aic = np.exp(-0.5 * np.array([model_results[m]["aic"] - min_aic for m in names]))
        w_aic /= w_aic.sum()
        w_bic = np.exp(-0.5 * np.array([model_results[m]["bic"] - min_bic for m in names]))
        w_bic /= w_bic.sum()
        for idx_m, m in enumerate(names):
            model_results[m]["delta_aic"] = model_results[m]["aic"] - min_aic
            model_results[m]["aic_weight"] = float(w_aic[idx_m])
            model_results[m]["delta_bic"] = model_results[m]["bic"] - min_bic
            model_results[m]["bic_weight"] = float(w_bic[idx_m])
        best_bic_model = min(names, key=lambda m: model_results[m]["bic"])
        best_aic_model = min(names, key=lambda m: model_results[m]["aic"])

    return {
        "experiment": exp_id,
        "times_h": [round(t / 3600.0, 4) for t in times_s],
        "n_fields": int(len(fields_df)),
        "n_vesicles_total": int(len(ves_df)),
        "selected_aic": best_aic_model,
        "selected_bic": best_bic_model,
        "models": model_results,
        "profile_target_model": target_m,
        "laplace_hessian_eigvals_z": lap["eigvals"].tolist(),
        "identifiability": ident_rows,
        "profiles": profiles_out,
    }


def evaluate_holdout_timepoints(
    exp_id: str,
    ves_hold: pd.DataFrame,
    fields_hold: pd.DataFrame,
    base_de_novo: dict,
    fitted_models: dict[str, dict],
) -> dict:
    """在留出超长期时间点（如 20261214 的 168 h / 1 w）上评估 0–48 h 拟合模型的预测外推与留出负对数似然。"""
    obs_proc = next(p for p in base_de_novo["processes"] if isinstance(p, dict))
    d_edges = np.asarray(obs_proc["config"]["diameter_edges_um"], dtype=np.float64)
    a_edges = obs_proc["config"]["aspect_edges"]
    d_centers = np.sqrt(d_edges[:-1] * d_edges[1:])
    hold_times_s = sorted(fields_hold["t_s"].unique().tolist())

    counts_hold = to_counts(ves_hold, fields_hold, d_edges.tolist(), a_edges)
    hold_cfgs = build_candidate_configs(base_de_novo, exp_id, hold_times_s)

    v_win = ves_hold[(ves_hold.diameter_um >= d_edges[0]) & (ves_hold.diameter_um < d_edges[-1])]
    obs_summary = []
    for t_s in hold_times_s:
        fg = fields_hold[np.isclose(fields_hold.t_s, t_s)]
        vg = v_win[np.isclose(v_win.t_s, t_s)]
        per_fld = vg.groupby("field").size()
        f_counts = [int(per_fld.get(f, 0)) for f in fg.field]
        diams = vg["diameter_um"].to_numpy() if len(vg) else np.array([])
        obs_summary.append(
            {
                "t_s": float(t_s),
                "t_h": round(float(t_s) / 3600.0, 4),
                "n_fields": int(len(fg)),
                "obs_vesicles_in_window": int(len(vg)),
                "obs_count_mean": float(np.mean(f_counts)),
                "obs_count_sd": float(np.std(f_counts, ddof=1)) if len(f_counts) > 1 else 0.0,
                "obs_diameter_mean_um": float(np.mean(diams)) if len(diams) else float("nan"),
                "obs_diameter_median_um": float(np.median(diams)) if len(diams) else float("nan"),
            }
        )

    model_preds = {}
    for m_name, cfg in hold_cfgs.items():
        if m_name not in fitted_models:
            continue
        prob_h = InferenceProblem(cfg)
        prob_h.set_data(counts_hold)
        z_mle = jnp.asarray(fitted_models[m_name]["mle_z"], dtype=jnp.float64)
        hold_nll = float(prob_h.neg_loglik_z(z_mle))
        theta_jax = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in fitted_models[m_name]["mle_theta"].items()}
        sim_ts = np.unique(np.concatenate([np.array([0.0]), np.asarray(hold_times_s, dtype=np.float64)]))
        idx_h = np.searchsorted(sim_ts, hold_times_s)
        sim_f = prob_h.experiments[0].model.simulate(theta_jax, jnp.asarray(sim_ts))
        pred_cnt = np.asarray(sim_f["obs/micro_count"])[idx_h]
        if "obs/micro_mean_diameter_um" in sim_f:
            pred_d = np.asarray(sim_f["obs/micro_mean_diameter_um"])[idx_h]
        else:
            pred_d = np.asarray(sim_f["obs/micro_prob"])[idx_h] @ d_centers
        model_preds[m_name] = {
            "holdout_nll": hold_nll,
            "predictions": [
                {
                    "t_h": round(float(t_s) / 3600.0, 4),
                    "pred_count_mean": float(pred_cnt[k]),
                    "pred_diameter_mean_um": float(pred_d[k]),
                }
                for k, t_s in enumerate(hold_times_s)
            ],
        }
    return {"observed": obs_summary, "models": model_preds}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/oleate_de_novo_microscopy.json")
    ap.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "oleate_microscopy_fit")
    ap.add_argument("--screen", type=int, default=64)
    ap.add_argument("--starts", type=int, default=5)
    ap.add_argument("--no-profile", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    base_cfg = json.loads((ROOT / args.config).read_text())
    t_start = time.time()

    all_summaries = {}

    # 1. 拟合 20260923 配对 T/F 数据集 (10 min – 24 h)
    v0923_path = args.processed / "oleate_20260923_vesicles.csv"
    f0923_path = args.processed / "oleate_20260923_fields.csv"
    if v0923_path.exists() and f0923_path.exists():
        v0923 = pd.read_csv(v0923_path)
        f0923 = pd.read_csv(f0923_path)
        all_summaries["oleate_20260923"] = fit_one_dataset(
            "oleate_20260923",
            v0923,
            f0923,
            base_cfg,
            args.out,
            n_screen=args.screen,
            n_local=args.starts,
            run_profiles=not args.no_profile,
        )

    # 2. 拟合 20261214 多视野配对 T/F 涡旋时间序列（聚焦 0–48 h 成囊与熟化主动力学窗口；168 h 留作超长期检验）
    v1214_path = args.processed / "oleate_20261214_tf_vesicles.csv"
    f1214_path = args.processed / "oleate_20261214_tf_fields.csv"
    if v1214_path.exists() and f1214_path.exists():
        v1214_all = pd.read_csv(v1214_path)
        f1214_all = pd.read_csv(f1214_path)
        # 主动力学窗口 <= 48 h (172800 s)
        f1214_fit = f1214_all[f1214_all.t_s <= 172800.0].copy()
        v1214_fit = v1214_all[v1214_all.t_s <= 172800.0].copy()
        if len(f1214_fit) > 0:
            summary_1214 = fit_one_dataset(
                "oleate_20261214_tf",
                v1214_fit,
                f1214_fit,
                base_cfg,
                args.out,
                n_screen=args.screen,
                n_local=args.starts,
                run_profiles=not args.no_profile,
            )
            f1214_hold = f1214_all[f1214_all.t_s > 172800.0].copy()
            v1214_hold = v1214_all[v1214_all.t_s > 172800.0].copy()
            if len(f1214_hold) > 0:
                summary_1214["holdout_gt_48h"] = evaluate_holdout_timepoints(
                    "oleate_20261214_tf",
                    v1214_hold,
                    f1214_hold,
                    base_cfg,
                    summary_1214["models"],
                )
            all_summaries["oleate_20261214_tf"] = summary_1214

    out_json = args.out / "fit_summary.json"
    out_json.write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2))
    print(f"\n全部 ODE 拟合与机制对比完成，总耗时 {time.time() - t_start:.1f}s，结果已保存至 {out_json}", flush=True)


if __name__ == "__main__":
    main()
