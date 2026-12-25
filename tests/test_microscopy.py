"""显微镜观测模型与数据转换。"""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from analysis.microscopy_data import to_counts
from analysis.problem import InferenceProblem
from observables.microscopy import (
    _GH_W,
    _GH_XI,
    DeNovoMicroscopy,
    de_novo_microscopy_expectation,
    microscopy_expectation,
    projected_size,
    spherocylinder,
)
from observables.noise import multinomial_loglik, poisson_loglik

PARAMS = {k: jnp.asarray(v) for k, v in dict(
    det_d_min=1.0, det_d_width=0.15, meas_sigma_d=0.1, meas_sigma_ar=0.1, field_volume=1e-15).items()}


def sphere(d):
    a = np.pi * d**2
    return a, a**1.5 / (6 * np.sqrt(np.pi))


@pytest.mark.parametrize("nu", [1.0 - 1e-6, 0.9, 0.6, 0.3, 0.05])
def test_spherocylinder_reproduces_area_and_volume(nu):
    area = 12.0
    r, length = spherocylinder(jnp.asarray(area), jnp.asarray(nu))
    r, length = float(r), float(length)
    assert 4 * np.pi * r**2 + 2 * np.pi * r * length == pytest.approx(area, rel=1e-9)
    vol = 4 / 3 * np.pi * r**3 + np.pi * r**2 * length
    assert 6 * np.sqrt(np.pi) * vol / area**1.5 == pytest.approx(nu, rel=1e-6)


def test_sphere_limit_and_elongation():
    a, _ = sphere(3.0)
    d, ar = projected_size(jnp.asarray(a), jnp.asarray(1.0))
    assert float(d) == pytest.approx(3.0, rel=1e-3) and float(ar) == pytest.approx(1.0, abs=1e-2)
    _, ar_lo = projected_size(jnp.asarray(a), jnp.asarray(0.3))
    _, ar_mid = projected_size(jnp.asarray(a), jnp.asarray(0.6))
    assert float(ar_lo) > float(ar_mid) > 1.5


def test_gradient_finite_for_spherical_vesicles():
    a, _ = sphere(3.0)
    g = jax.grad(lambda nu: projected_size(jnp.asarray(a), nu)[1])(jnp.asarray(1.0))
    assert np.isfinite(float(g))


def test_expectation_detection_and_normalization():
    d_edges = jnp.geomspace(0.5, 40.0, 21)
    a_edges = jnp.asarray([1e-6, 1.3, 2.0, 4.0, 1e6])
    diam = np.array([0.3, 3.0])  # 0.3 µm 远低于检测阈值
    area = jnp.asarray(np.pi * diam**2)
    vol = jnp.asarray((np.pi * diam**2) ** 1.5 / (6 * np.sqrt(np.pi)))
    n = jnp.asarray([1e18, 1e15])
    prob, count = microscopy_expectation(n, n * vol, area, PARAMS, d_edges, a_edges)
    assert float(prob.sum()) == pytest.approx(1.0, rel=1e-9)
    # 可见的只有 3 µm 那一群：期望计数 ≈ 1e15 · 1e-15 · p_det(3 µm) ≈ 1
    assert float(count) == pytest.approx(1.0, rel=1e-3)
    p2 = np.asarray(prob).reshape(20, 4)
    assert p2[:, 0].sum() > 0.99  # 球形 → 长宽比 < 1.3


def test_likelihoods_peak_at_truth():
    p = jnp.asarray([0.2, 0.5, 0.3])
    c = jnp.asarray([20.0, 50.0, 30.0])
    assert float(multinomial_loglik(p, c)) > float(multinomial_loglik(jnp.asarray([0.3, 0.4, 0.3]), c))
    counts = jnp.asarray([4.0, 6.0, 5.0])
    assert float(poisson_loglik(5.0, counts)) > float(poisson_loglik(7.0, counts))


def test_to_counts_bins_and_keeps_empty_fields():
    ves = pd.DataFrame({
        "experiment": ["e"] * 4, "t_s": [0.0] * 4, "field": [1, 1, 2, 2],
        "diameter_um": [1.0, 3.0, 3.0, 100.0],  # 100 µm 超出窗口
        "aspect_ratio": [1.1, 2.5, 5.0, 1.0],
    })
    fields = pd.DataFrame({"experiment": ["e"] * 3, "t_s": [0.0] * 3, "field": [1, 2, 3]})
    d_edges, a_edges = [0.5, 2.0, 40.0], [1e-6, 1.3, 2.0, 4.0, 1e6]
    out = to_counts(ves, fields, d_edges, a_edges)
    f = out[out.observable == "microscopy/fields"].sort_values("index").value.tolist()
    assert f == [2.0, 1.0, 0.0]  # 视野 3 没有囊泡，100 µm 的被剔除
    cells = out[out.observable == "microscopy/cells"].set_index("index").value.to_dict()
    assert cells == {0: 1.0, 6: 1.0, 7: 1.0}  # (d0,a0) (d1,a2) (d1,a3)


def test_to_counts_rejects_unknown_field():
    ves = pd.DataFrame({"experiment": ["e"], "t_s": [0.0], "field": [9], "diameter_um": [2.0], "aspect_ratio": [1.0]})
    fields = pd.DataFrame({"experiment": ["e"], "t_s": [0.0], "field": [1]})
    with pytest.raises(ValueError, match="视野表"):
        to_counts(ves, fields, [0.5, 40.0], [1e-6, 1e6])


def test_poisson_loglik_zero_mean_and_mask():
    # t=0 零囊泡极限下 mean=0, counts=0 时对数似然与梯度均有限且精确
    val, grad = jax.value_and_grad(lambda m: poisson_loglik(m, jnp.asarray([0.0])))(jnp.asarray(0.0))
    assert float(val) == pytest.approx(0.0, abs=1e-15)
    assert float(grad) == pytest.approx(-1.0, rel=1e-12)

    means = jnp.asarray([[2.0], [5.0]])
    padded_counts = jnp.asarray([[1.0, 3.0, 0.0], [4.0, 0.0, 0.0]])
    mask = jnp.asarray([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    masked_ll = float(poisson_loglik(means, padded_counts, mask=mask))
    exact_ll = float(poisson_loglik(jnp.asarray(2.0), jnp.asarray([1.0, 3.0]))
                     + poisson_loglik(jnp.asarray(5.0), jnp.asarray([4.0])))
    assert masked_ll == pytest.approx(exact_ll, rel=1e-12)


def test_de_novo_microscopy_area_conservation_and_zero_state_gradients():
    d_edges = jnp.geomspace(1.0, 40.0, 17)
    for sigma in (0.15, 0.45, 0.75):
        # E[exp(2 * sigma * xi)] == exp(2 * sigma^2)，保证 E[pi * D^2] == mean_area
        moment2 = float(jnp.sum(_GH_W * jnp.exp(2.0 * sigma * _GH_XI)))
        assert moment2 == pytest.approx(np.exp(2.0 * sigma**2), rel=1e-11)

    p = {
        k: jnp.asarray(v, dtype=jnp.float64)
        for k, v in dict(
            a_lipid=0.15e-6,
            d0_ves=2.0,
            sigma_ln_d=0.45,
            det_d_min=1.8,
            det_d_width=0.25,
            meas_sigma_d=0.08,
            field_volume=1.4e-12,
        ).items()
    }
    # t=0 全零状态下概率归一化、期望计数严格为 0，且梯度无 NaN
    prob0, count0, meand0 = de_novo_microscopy_expectation(jnp.asarray(0.0), jnp.asarray(0.0), p, d_edges)
    assert float(prob0.sum()) == pytest.approx(1.0, rel=1e-9)
    assert float(count0) == 0.0
    assert float(meand0) > 1.8

    # 大多分散度 (sigma_ln_d = 0.75 与上界 0.95) + 窄测量误差 (meas_sigma_d = 0.08) 下分格概率应平滑单峰、无求积梳状振荡
    d_edges_96 = jnp.geomspace(1.85, 96.31, 21)
    for sig_val in (0.75, 0.95):
        for l_mM, c_pM in ((4.0, 20.0), (4.8, 3.0)):
            prob_wide, _, _ = de_novo_microscopy_expectation(
                jnp.asarray(l_mM),
                jnp.asarray(c_pM),
                {**p, "d0_ves": jnp.asarray(3.6), "sigma_ln_d": jnp.asarray(sig_val)},
                d_edges_96,
            )
            diffs = np.diff(np.asarray(prob_wide))
            sign_changes = int(np.sum((diffs[:-1] * diffs[1:]) < -1e-10))
            assert sign_changes <= 1, f"sigma={sig_val}, C={c_pM} 分格概率出现梳状求积伪影：{prob_wide}"

    # 均面积单调增大时，期望被测直径必须严格单调平滑上升（无节点跨越分格上界引起的周期波纹）
    c_grid = jnp.geomspace(40.0, 2.0, 40)
    mean_ds = jax.vmap(
        lambda c_val: de_novo_microscopy_expectation(
            jnp.asarray(4.8), c_val, {**p, "sigma_ln_d": jnp.asarray(0.95)}, jnp.geomspace(1.85, 35.85, 16)
        )[2]
    )(c_grid)
    assert np.all(np.diff(np.asarray(mean_ds)) > 0.0), f"mean_det_d 出现非单调求积振荡：{mean_ds}"

    # 截断对数正态条件一阶矩校验：当真实粒径靠近测量窗口上界时，必须包含 −meas_sigma_d 指数倾斜修正
    d_narrow = jnp.array([1.0, 10.0], dtype=jnp.float64)
    p_trunc = {
        **p,
        "sigma_ln_d": jnp.asarray(1e-6),  # 单分散极限 D ≡ d0_ves = 10 µm（恰好位于窗口上界）
        "d0_ves": jnp.asarray(10.0),
        "det_d_min": jnp.asarray(0.1),
        "det_d_width": jnp.asarray(0.02),
        "meas_sigma_d": jnp.asarray(0.30),
    }
    l_at_10um = 10.0 * 1e-9 * (np.pi * 10.0**2) / 0.15e-6
    _, _, mean_at_upper = de_novo_microscopy_expectation(jnp.asarray(l_at_10um), jnp.asarray(10.0), p_trunc, d_narrow)
    # D=10 µm 且仅保留 D_meas < 10 µm 时，条件期望测量直径必须严格小于 10 µm（旧未倾斜公式会错误给出 10·exp(0.045)=10.46 µm）
    assert float(mean_at_upper) < 10.0
    sigma_m = 0.30
    exact_half_trunc = (
        10.0
        * np.exp(0.5 * sigma_m**2)
        * (float(jax.scipy.stats.norm.cdf(-sigma_m)) - float(jax.scipy.stats.norm.cdf((np.log(0.1) - sigma_m**2) / sigma_m)))
        / (0.5 - float(jax.scipy.stats.norm.cdf(np.log(0.1) / sigma_m)))
    )
    assert float(mean_at_upper) == pytest.approx(exact_half_trunc, rel=1e-4)

    g_fn = jax.grad(
        lambda sig: de_novo_microscopy_expectation(
            jnp.asarray(0.0), jnp.asarray(0.0), {**p, "sigma_ln_d": sig}, d_edges
        )[0].sum()
    )
    assert np.isfinite(float(g_fn(jnp.asarray(0.45))))

    obs = DeNovoMicroscopy([1.0, 2.0, 4.0])
    assert obs.n_cells == 2
    with pytest.raises(ValueError, match="严格递增"):
        DeNovoMicroscopy([2.0, 2.0, 4.0])
    with pytest.raises(ValueError, match="单一长宽比分格"):
        DeNovoMicroscopy([1.0, 2.0, 4.0], aspect_edges=[0.5, 1.5, 3.0])


def test_inference_problem_supports_uneven_fields_and_de_novo_ode():
    d_edges = np.geomspace(1.0, 40.0, 9).tolist()
    a_edges = [1e-6, 1e6]
    model_cfg = {
        "processes": [
            "plugins.membrane.process:MinimalDeNovoVesiculation",
            {
                "spec": "observables.microscopy:DeNovoMicroscopy",
                "config": {"diameter_edges_um": d_edges, "aspect_edges": a_edges},
            },
        ],
        "state": {
            "env/micelle_lipid": {"value": 5.0, "unit": "mM"},
            "ves/membrane_lipid": {"value": 0.0, "unit": "mM"},
            "ves/conc": {"value": 0.0, "unit": "pM"},
        },
        "params": {
            "cac": {"value": 0.15, "unit": "mM", "source": "literature", "ref": "Budin 2009"},
            "k_nuc_v": {
                "value": 1.5e-6,
                "unit": "1/s",
                "source": "estimate",
                "ref": "Rasi 2003",
                "prior": {"dist": "lognormal", "median": 1.5e-6, "sigma_log10": 1.5},
            },
            "n_nuc_v": {"value": 2.0, "unit": "dimensionless", "source": "literature", "ref": "Rasi 2003"},
            "k_mat": {
                "value": 1.2e-3,
                "unit": "1/(mM*s)",
                "source": "estimate",
                "ref": "Rasi 2003",
                "prior": {"dist": "lognormal", "median": 1.2e-3, "sigma_log10": 1.0},
            },
            "k_inc": {"value": 7e-4, "unit": "1/(mM*s)", "source": "literature", "ref": "Chen 2004"},
            "k_fuse": {"value": 2e6, "unit": "1/(M*s)", "source": "literature", "ref": "Cheng 2003"},
            "a_lipid": {"value": 0.15, "unit": "nm**2", "source": "literature", "ref": "Chen 2004"},
            "d0_ves": {"value": 2.0, "unit": "um", "source": "estimate", "ref": "Blochliger 1998"},
            "sigma_ln_d": {"value": 0.4, "unit": "dimensionless", "source": "estimate", "ref": "polydispersity"},
            "det_d_min": {"value": 1.8, "unit": "um", "source": "estimate", "ref": "40x T/F"},
            "det_d_width": {"value": 0.25, "unit": "um", "source": "estimate", "ref": "40x T/F"},
            "meas_sigma_d": {"value": 0.08, "unit": "dimensionless", "source": "estimate", "ref": "40x T/F"},
            "field_volume": {
                "value": 1.0,
                "unit": "nL",
                "source": "estimate",
                "ref": "FOV effective sampling volume",
                "prior": {"dist": "lognormal", "median": 1.0, "sigma_log10": 1.5},
            },
        },
        "solver": {"method": "Kvaerno5", "rtol": 1e-10, "atol": 1e-14},
        "time": {"t_end": {"value": 4, "unit": "h"}, "n_points": 25},
    }
    inf_cfg = {
        "model": model_cfg,
        "experiments": [{"id": "real_test", "role": "fit"}],
        "observations": {
            "microscopy": {
                "kind": "microscopy",
                "prob": "obs/micro_prob",
                "count": "obs/micro_count",
                "times": {"values": [10, 60, 240], "unit": "min"},
                "outlier_fraction": 0.01,
            }
        },
        "fit": ["k_nuc_v", "k_mat", "field_volume"],
    }
    prob = InferenceProblem(inf_cfg)
    # 三个时间点分别有 1、2、3 个视野（含 10 min 空视野）
    fields = pd.DataFrame(
        [
            {"experiment": "real_test", "t_s": 600.0, "field": "f1"},
            {"experiment": "real_test", "t_s": 3600.0, "field": "f1"},
            {"experiment": "real_test", "t_s": 3600.0, "field": "f2"},
            {"experiment": "real_test", "t_s": 14400.0, "field": "f1"},
            {"experiment": "real_test", "t_s": 14400.0, "field": "f2"},
            {"experiment": "real_test", "t_s": 14400.0, "field": "f3"},
        ]
    )
    vesicles = pd.DataFrame(
        [
            {"experiment": "real_test", "t_s": 3600.0, "field": "f1", "diameter_um": 3.2, "aspect_ratio": 1.0},
            {"experiment": "real_test", "t_s": 3600.0, "field": "f2", "diameter_um": 4.1, "aspect_ratio": 1.0},
            {"experiment": "real_test", "t_s": 14400.0, "field": "f1", "diameter_um": 4.8, "aspect_ratio": 1.0},
            {"experiment": "real_test", "t_s": 14400.0, "field": "f2", "diameter_um": 5.5, "aspect_ratio": 1.0},
            {"experiment": "real_test", "t_s": 14400.0, "field": "f3", "diameter_um": 6.2, "aspect_ratio": 1.0},
        ]
    )
    counts = to_counts(vesicles, fields, d_edges, a_edges)
    prob.set_data(counts)
    assert prob.n_observations("fit") == 6 + 5

    z0 = jnp.zeros(3, dtype=jnp.float64)
    # 首观测时刻 t = 600 s > 0 时，模型必须从 t = 0 积分而非把 y0 放在 t = 600 s
    pred0 = prob.predict(prob.experiments[0], prob.theta_from_z(z0))
    assert float(pred0["microscopy"]["count"][0]) > 0.0
    val, grad = jax.value_and_grad(prob.neg_log_post_z)(z0)
    assert np.isfinite(float(val))
    assert np.all(np.isfinite(np.asarray(grad)))

    # 缺少某一配置时间点的视野时必须显式报错
    bad_fields = fields[fields.t_s != 600.0]
    with pytest.raises(ValueError, match="没有任何视野记录"):
        prob.set_data(to_counts(vesicles, bad_fields, d_edges, a_edges))

    # 数据表含超出配置采样时刻的留出时间点时，n_observations 仅统计当前似然实际使用的观测点
    extra_fields = pd.concat([fields, pd.DataFrame([{"experiment": "real_test", "t_s": 86400.0, "field": "f_hold"}])], ignore_index=True)
    extra_ves = pd.concat(
        [vesicles, pd.DataFrame([{"experiment": "real_test", "t_s": 86400.0, "field": "f_hold", "diameter_um": 7.0, "aspect_ratio": 1.0}])],
        ignore_index=True,
    )
    prob.set_data(to_counts(extra_ves, extra_fields, d_edges, a_edges))
    assert prob.n_observations("fit") == 6 + 5


def test_native_f_scoring_prevents_binning2_bicubic_false_positive_inflation():
    """回归校验：2×2 合并采集 (1200×1200) 的荧光打分在纯背景白噪声下不发生假阳性暴涨，同时保留真实荧光囊泡。"""
    from analysis.extract_oleate_microscopy import score_candidates_native_f

    rng = np.random.default_rng(20261214)
    raw_t_1200 = np.full((1200, 1200), 2000.0, dtype=np.float32)
    raw_f_1200 = (1000.0 + rng.normal(0.0, 250.0, size=(1200, 1200))).astype(np.float32)

    # 300 个纯随机背景小半径候选 (r_2400 = 6.5 px → r_1200 = 3.25 px)
    xs = rng.uniform(250.0, 2150.0, size=300)
    ys = rng.uniform(250.0, 2150.0, size=300)
    null_cands = [{"x": float(x), "y": float(y), "r": 6.5} for x, y in zip(xs, ys)]
    score_candidates_native_f(raw_t_1200, raw_f_1200, null_cands, f_score_threshold=0.5)
    fpr = np.mean([c["f_selected"] for c in null_cands])
    assert fpr <= 0.015, f"1200×1200 小半径背景假阳性率过高：{fpr:.3f}"
    assert null_cands[0]["f_threshold_eff"] > 0.85

    # 注入 1 个真实荧光微囊泡 (r_2400 = 6.5 px) 与 1 个中大囊泡 (r_2400 = 24.0 px)
    yy, xx = np.ogrid[:1200, :1200]
    raw_f_1200[(xx - 400) ** 2 + (yy - 400) ** 2 <= 3.5**2] += 700.0
    raw_f_1200[(xx - 800) ** 2 + (yy - 800) ** 2 <= 12.0**2] += 300.0
    pos_cands = [{"x": 800.0, "y": 800.0, "r": 6.5}, {"x": 1600.0, "y": 1600.0, "r": 24.0}]
    score_candidates_native_f(raw_t_1200, raw_f_1200, pos_cands, f_score_threshold=0.5)
    assert pos_cands[0]["f_selected"] and pos_cands[0]["f_score"] > 2.0
    assert pos_cands[1]["f_selected"] and pos_cands[1]["f_threshold_eff"] == pytest.approx(0.5, abs=1e-4)

    # 混合分辨率鲁棒性：透射 T 为 2400×2400 (1×1) 而荧光 F 为 1200×1200 (2×2) 时不发生掩膜维度不匹配
    raw_t_2400 = np.full((2400, 2400), 2000.0, dtype=np.float32)
    mixed_cands = [{"x": 1600.0, "y": 1600.0, "r": 24.0}, {"x": -100.0, "y": -100.0, "r": 8.0}]
    score_candidates_native_f(raw_t_2400, raw_f_1200, mixed_cands, f_score_threshold=0.5)
    assert mixed_cands[0]["f_selected"] and mixed_cands[0]["f_score"] == pytest.approx(pos_cands[1]["f_score"], rel=1e-5)
    assert not mixed_cands[1]["f_selected"] and np.isnan(mixed_cands[1]["f_score"])


def test_summarize_dataset_handles_zero_row_untyped_vesicle_dataframe():
    from analysis.extract_oleate_microscopy import summarize_dataset

    fields_df = pd.DataFrame(
        [
            {"experiment": "oleate_empty", "t_s": 600.0, "field": "f1"},
            {"experiment": "oleate_empty", "t_s": 600.0, "field": "f2"},
        ]
    )
    out = summarize_dataset(pd.DataFrame([]), fields_df)
    assert len(out) == 1
    assert out.loc[0, "n_fields"] == 2
    assert out.loc[0, "n_vesicles"] == 0
    assert out.loc[0, "mean_count_per_field"] == 0.0
    assert np.isnan(out.loc[0, "mean_diameter_um"])

    out_empty_fields = summarize_dataset(pd.DataFrame([]), pd.DataFrame([]))
    assert len(out_empty_fields) == 0


def test_adaptive_profile_scan_resolves_steep_and_asymmetric_tails():
    from analysis.fit import FitResult, Fitter, classify_profile
    from analysis.run_oleate_microscopy_fit import adaptive_profile_scan

    d_edges = [1.85, 4.0, 9.0, 20.0, 45.0]
    a_edges = [1e-6, 1e6]
    cfg = {
        "model": {
            "processes": [
                "plugins.membrane.process:MinimalDeNovoVesiculation",
                {
                    "spec": "observables.microscopy:DeNovoMicroscopy",
                    "config": {"diameter_edges_um": d_edges, "aspect_edges": a_edges},
                },
            ],
            "state": {
                "env/micelle_lipid": {"value": 5.0, "unit": "mM"},
                "ves/membrane_lipid": {"value": 0.0, "unit": "mM"},
                "ves/conc": {"value": 0.0, "unit": "pM"},
            },
            "params": {
                "cac": {"value": 0.15, "unit": "mM", "source": "literature", "ref": "Budin 2009"},
                "k_nuc_v": {
                    "value": 1.0e-7,
                    "unit": "1/s",
                    "source": "estimate",
                    "ref": "Rasi 2003",
                    "prior": {"dist": "lognormal", "median": 1.0e-7, "sigma_log10": 1.5},
                },
                "n_nuc_v": {"value": 2.0, "unit": "dimensionless", "source": "literature", "ref": "Rasi 2003"},
                "k_mat": {"value": 2.0e-6, "unit": "1/(mM*s)", "source": "literature", "ref": "Rasi 2003"},
                "k_inc": {
                    "value": 2.0e-5,
                    "unit": "1/(mM*s)",
                    "source": "estimate",
                    "ref": "Chen 2004",
                    "prior": {"dist": "lognormal", "median": 2.0e-5, "sigma_log10": 1.5},
                },
                "k_fuse": {"value": 0.0, "unit": "1/(M*s)", "source": "literature", "ref": "no fusion"},
                "a_lipid": {"value": 0.15, "unit": "nm**2", "source": "literature", "ref": "Chen 2004"},
                "d0_ves": {"value": 3.0, "unit": "um", "source": "literature", "ref": "Blochliger 1998"},
                "sigma_ln_d": {"value": 0.45, "unit": "dimensionless", "source": "literature", "ref": "poly"},
                "det_d_min": {"value": 2.0, "unit": "um", "source": "estimate", "ref": "40x"},
                "det_d_width": {"value": 0.25, "unit": "um", "source": "estimate", "ref": "40x"},
                "meas_sigma_d": {"value": 0.08, "unit": "dimensionless", "source": "estimate", "ref": "40x"},
                "field_volume": {"value": 0.1, "unit": "nL", "source": "literature", "ref": "FOV"},
            },
            "solver": {"method": "Kvaerno5", "rtol": 1e-10, "atol": 1e-14},
            "time": {"t_end": {"value": 8, "unit": "h"}, "n_points": 33},
        },
        "experiments": [{"id": "prof_exp", "role": "fit"}],
        "observations": {
            "microscopy": {
                "kind": "microscopy",
                "prob": "obs/micro_prob",
                "count": "obs/micro_count",
                "times": {"values": [1, 4, 8], "unit": "h"},
                "outlier_fraction": 0.01,
            }
        },
        "fit": ["k_nuc_v", "k_inc"],
    }
    prob = InferenceProblem(cfg)
    fields = pd.DataFrame(
        [{"experiment": "prof_exp", "t_s": float(h * 3600), "field": f"f{j}"} for h in (1, 4, 8) for j in (1, 2)]
    )
    rng = np.random.default_rng(7)
    ves_rows = []
    for h, n_per, d_mu in ((1, 8, 3.3), (4, 24, 5.2), (8, 35, 8.5)):
        for j in (1, 2):
            for d in rng.lognormal(np.log(d_mu), 0.35, size=n_per):
                ves_rows.append(
                    {"experiment": "prof_exp", "t_s": float(h * 3600), "field": f"f{j}", "diameter_um": float(d), "aspect_ratio": 1.0}
                )
    prob.set_data(to_counts(pd.DataFrame(ves_rows), fields, d_edges, a_edges))
    fitter = Fitter(prob)
    map_r = fitter.map()
    mle_r = fitter.mle(map_r.z)
    lap = fitter.laplace(map_r.z)

    # 故意传入偏小的 sd_z = 0.025 测试自适应向外延展越过 3.8415 且中心附近有精细采样点
    prof = adaptive_profile_scan(fitter, mle_r, 1, sd_z=min(float(lap["sd_z"][1]), 0.025), max_ext_steps=6)
    idf = classify_profile("k_inc", prof)
    assert idf.status == "identifiable"
    assert idf.ci_low is not None and idf.ci_high is not None
    # 验证在 (0, 3.8415) 置信碗内部存在真实采样点（而非一步跳到 Δ > 30）
    interior_pts = np.sum((prof["delta"] > 0.05) & (prof["delta"] < 3.8415))
    assert interior_pts >= 2
