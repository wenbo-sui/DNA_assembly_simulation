"""油酸囊泡自发成囊 ODE + DNA 纳米管变体积 Gillespie 混合模型的基准测试。

覆盖：
1. core/ 目录零改动校验与融合路径可微端到端测试；
2. 油酸 de novo 成囊脂质守恒、诱导滞后期及“种子囊泡消除滞后期”（Blöchliger et al. 1998）；
3. DNA 纳米管矩方程单体守恒与热力学临界浓度平衡（Mardanlou et al. 2018）；
4. Giddings (1968) 刚性细杆球腔排斥分配系数精确几何边界；
5. Carletti & Filisetti (2012) 指数膨胀原细胞体积 V(t) = V0·e^{γt} 中的精确解析生存分布校验；
6. 离散 Gillespie 全反应通道整数质量守恒、变体积稀释解聚与 M1/M2 混合模拟端到端复现性。
"""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.run import prepare, run
from plugins.dna_nanotube.gillespie import simulate_variable_volume_gillespie
from plugins.dna_nanotube.hybrid import run_hybrid_coassembly
from plugins.dna_nanotube.physics import OMEGA_MM_PER_UM3, rigid_rod_capture_factor

ROOT = Path(__file__).resolve().parent.parent


def test_core_directory_remains_untouched():
    """设计方案原则 3 验收标准：新增共组装模块不修改 core/ 目录下的任何已追踪文件。"""
    diff = subprocess.run(
        ["git", "diff", "--name-only", "HEAD", "--", "core/"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert diff == "", f"core/ 目录被修改：{diff}"


def test_fused_macroscopic_coassembly_conservation_and_equilibrium():
    """宏观融合路径：油酸三态脂质严格守恒、DNA 总 tile 严格守恒、游离单体趋近临界浓度 K_d = 0.11 µM。"""
    cfg = json.loads((ROOT / "configs" / "coassembly_fused_macroscopic.json").read_text())
    ds = run(cfg)

    total_lipid = (
        ds["env/micelle_lipid"].values
        + ds["env/bilayer_lipid"].values
        + ds["ves/membrane_lipid"].values
    )
    np.testing.assert_allclose(total_lipid, 5.0, rtol=1e-8)

    total_dna = ds["dna/monomer"].values + ds["dna/polymer_tile"].values
    np.testing.assert_allclose(total_dna, 300.0, rtol=1e-9)  # 300 nM

    # 长时间后胶束趋近 CAC = 0.15 mM，DNA 游离单体趋近 c_crit = 110 nM
    assert ds["env/micelle_lipid"].values[-1] == pytest.approx(0.15, abs=5e-3)
    assert ds["dna/monomer"].values[-1] == pytest.approx(110.0, rel=0.05)
    assert ds["dna/mean_length_um"].values[-1] > 0.5


def test_de_novo_vesiculation_lag_phase_eliminated_by_seed_vesicles():
    """复现 Blöchliger et al. (1998) & Rasi, Mavelli & Luisi (2003) 经典基质效应：
    无种子自发成囊具有明显滞后期（闭合通量峰值出现在 t > 5 min）；加入预成种子囊泡消除滞后期。
    """
    base = json.loads((ROOT / "configs" / "coassembly_fused_macroscopic.json").read_text())
    ds_unseeded = run(base)
    ts = ds_unseeded["t"].values
    flux_unseeded = ds_unseeded["ves/closure_flux"].values
    t_peak_unseeded = ts[int(np.argmax(flux_unseeded))]
    assert t_peak_unseeded > 300.0  # 无种子滞后期 > 5 min

    # 加入 1.0 mM 预存种子囊泡（保持新增胶束 5.0 mM）
    seeded = copy.deepcopy(base)
    a_lip_um2 = 0.15e-6
    n_a = 6.02214076e23
    d0 = 1.6
    a0 = np.pi * d0**2
    v0 = (np.pi / 6.0) * d0**3
    conc_pM = 1e9 * 1.0 / (a0 / a_lip_um2)
    vol_frac = (conc_pM * 1e-9 * n_a * v0) / 1e15
    seeded["state"]["ves/membrane_lipid"]["value"] = 1.0
    seeded["state"]["ves/conc"]["value"] = float(conc_pM)
    seeded["state"]["ves/volume_frac"]["value"] = float(vol_frac)
    seeded["state"]["ves/solute_total"]["value"] = float(vol_frac * 240.0)
    ds_seeded = run(seeded)

    # 比较胶束消耗 50% 所需半衰期：有种子时显著短于无种子
    m_unseeded = ds_unseeded["env/micelle_lipid"].values
    m_seeded = ds_seeded["env/micelle_lipid"].values
    half_level = 0.5 * (5.0 + 0.15)
    t50_unseeded = ts[int(np.argmax(m_unseeded <= half_level))]
    t50_seeded = ts[int(np.argmax(m_seeded <= half_level))]
    assert t50_seeded < 0.45 * t50_unseeded

    # 同时验证融合路径对成囊动力学参数端到端可求梯度
    prep = prepare(base)
    grad_fn = jax.grad(lambda k_m: prep.simulate({"k_mat": k_m})["ves/membrane_lipid"][-1])
    g = grad_fn(jnp.asarray(0.0012))
    assert np.isfinite(float(g))


def test_smoluchowski_isotonic_fusion_analytic_and_pure_fick_zero_flux():
    """验证热力学净化后的两项核心性质：
    1. solute_permeation_rate 为纯 Fick 第一定律：等渗但非球形 (ν < 1) 时溶质通量严格为 0；
    2. 无游离胶束时预存囊泡在 TANa 中的双分子融合精确服从 Smoluchowski 解析解
       C_ves(t) = C0 / (1 + k_fuse · C0 · t)，单囊泡平均体积线性增长且全程严格等渗。
    """
    from plugins.membrane.physics import solute_permeation_rate

    # 面积 25 µm²、体积 4 µm³ → ν ≈ 0.17 << 1（高度拉长扁平），但 c_in == c_out = 240 mM → 纯 Fick 通量必为 0
    flux = solute_permeation_rate(
        jnp.asarray(4.0), jnp.asarray(25.0), jnp.asarray(4.0 * 240.0), jnp.asarray(1e-3), jnp.asarray(240.0)
    )
    assert float(flux) == 0.0

    cfg = json.loads((ROOT / "configs" / "coassembly_fused_macroscopic.json").read_text())
    cfg["state"]["env/micelle_lipid"]["value"] = 0.0  # 无胶束：纯测试 Smoluchowski 囊泡融合解析解
    c0_pM = 80.0
    a_lip_um2 = 0.15e-6
    n_a = 6.02214076e23
    d0 = 1.6
    a0 = np.pi * d0**2
    v0 = (np.pi / 6.0) * d0**3
    l0_mM = c0_pM * 1e-9 * (a0 / a_lip_um2)
    vol_frac0 = (c0_pM * 1e-9 * n_a * v0) / 1e15
    cfg["state"]["ves/membrane_lipid"]["value"] = float(l0_mM)
    cfg["state"]["ves/conc"]["value"] = c0_pM
    cfg["state"]["ves/volume_frac"]["value"] = float(vol_frac0)
    cfg["state"]["ves/solute_total"]["value"] = float(vol_frac0 * 240.0)

    ds = run(cfg)
    ts = ds["t"].values
    k_fuse_pM = 2.0e6 * 1e-12  # 2e6 1/(M*s) = 2e-6 1/(pM*s)
    expected_c = c0_pM / (1.0 + k_fuse_pM * c0_pM * ts)
    np.testing.assert_allclose(ds["ves/conc"].values, expected_c, rtol=1e-6)
    np.testing.assert_allclose(ds["ves/mean_volume"].values, v0 * (1.0 + k_fuse_pM * c0_pM * ts), rtol=1e-6)
    np.testing.assert_allclose(ds["ves/solute_total"].values / ds["ves/volume_frac"].values, 240.0, rtol=1e-9)


def test_giddings_rigid_rod_capture_factor_exact_geometry():
    """验证 Giddings (1968) 刚性细杆球腔排斥系数 K_rod(L, d) = 1 − 1.5(L/d) + 0.5(L/d)³。"""
    d = jnp.asarray(2.0)
    assert float(rigid_rod_capture_factor(jnp.asarray(0.0), d)) == pytest.approx(1.0)
    # L/d = 0.5 → 1 - 0.75 + 0.5 * 0.125 = 0.3125
    assert float(rigid_rod_capture_factor(jnp.asarray(1.0), d)) == pytest.approx(0.3125, rel=1e-12)
    assert float(rigid_rod_capture_factor(jnp.asarray(2.0), d)) == pytest.approx(0.0)
    assert float(rigid_rod_capture_factor(jnp.asarray(3.5), d)) == pytest.approx(0.0)


def test_carletti_filisetti_2012_variable_volume_gillespie_exact_survival():
    """对照 Carletti & Filisetti (2012) 动态变体积非齐次生存积分的精确解析解！

    设原细胞内仅有 N_1(0) = 2 个单体，发生二阶成核反应 (n_nuc = 2)，无延伸/解离/连接 (k_elong = k_join = 0)，
    体积按指数膨胀：V(t) = V0 · exp(γ·t)。
    瞬时成核倾向 a(t) = α0 · exp(−γ·t)，其中 α0 = 2·k_nuc / (c_crit · Ω(V0))。
    理论精确成核累积概率为：
        F_exact(t) = 1 − exp(−(α0 / γ) · (1 − exp(−γ·t)))。
    注意：当 t → ∞ 时，因体积膨胀稀释快于碰撞，成核概率饱和于 1 − exp(−α0/γ) < 1，
    这与常体积 Gillespie 预测的 100% 成核有本质区别。
    """
    v0 = 1.0
    gamma = 0.5  # 1/s
    c_crit = 1.0e-4  # mM
    omega0 = OMEGA_MM_PER_UM3 * v0
    alpha0 = 0.6  # 1/s → α0 / γ = 1.2，渐近成核率 = 1 − e^{−1.2} ≈ 0.6988
    k_nuc = 0.5 * alpha0 * c_crit * omega0

    ts_grid = jnp.linspace(0.0, 10.0, 21)
    vol_grid = v0 * jnp.exp(gamma * ts_grid)
    save_ts = jnp.array([0.0, 0.5, 1.0, 2.0, 4.0, 10.0])

    n_trials = 4000
    keys = jax.random.split(jax.random.PRNGKey(12345), n_trials)
    tubes0 = jnp.zeros((4,), dtype=jnp.int64)

    sim_batch = jax.jit(
        jax.vmap(
            lambda rk: simulate_variable_volume_gillespie(
                rk,
                ts_grid,
                vol_grid,
                jnp.int64(2),
                tubes0,
                save_ts,
                jnp.float64(k_nuc),
                jnp.float64(2.0),
                jnp.float64(0.0),
                jnp.float64(c_crit),
                jnp.float64(0.0),
            )
        )
    )
    out = sim_batch(keys)
    nucleated = np.asarray(jnp.sum(out["tubes"], axis=-1) > 0)  # [n_trials, len(save_ts)]
    emp_cdf = nucleated.mean(axis=0)
    exact_cdf = 1.0 - np.exp(-(alpha0 / gamma) * (1.0 - np.exp(-gamma * np.asarray(save_ts))))

    # 4000 次独立轨迹的标准误 ≤ 0.5 / √4000 ≈ 0.0079，3.2σ 容差为 0.026
    np.testing.assert_allclose(emp_cdf, exact_cdf, atol=0.026)
    # 明确验证膨胀体积导致的“永不成核逃逸率” (~30.1%) 显著大于 0
    assert emp_cdf[-1] < 0.75


def test_gillespie_mass_conservation_and_dilution_depolymerization():
    """验证全反应通道下离散 tile 拷贝数严格逐位守恒，以及体积膨胀稀释引起的亚临界解聚。"""
    # 1. 全通道活跃反应下的精确整数质量守恒
    ts_grid = jnp.linspace(0.0, 1800.0, 61)
    vol_grid = 4.0 * (1.0 + 0.5 * (ts_grid / 1800.0))  # 4 → 6 µm³ 动态膨胀
    save_ts = jnp.linspace(0.0, 1800.0, 13)
    mon0 = jnp.int64(900)
    tub0 = jnp.zeros((32,), dtype=jnp.int64)

    res = simulate_variable_volume_gillespie(
        jax.random.PRNGKey(77),
        ts_grid,
        vol_grid,
        mon0,
        tub0,
        save_ts,
        k_nuc=jnp.float64(5e-6),
        n_nuc=jnp.float64(3.0),
        k_elong=jnp.float64(3.47e3),  # 3.47e6 M⁻¹s⁻¹ = 3.47e3 mM⁻¹s⁻¹
        c_crit=jnp.float64(1.1e-4),   # 110 nM
        k_join=jnp.float64(1.0e3),
    )
    assert not bool(res["overflow"])
    total_each_t = np.asarray(res["monomers"]) + np.asarray(res["tubes"]).sum(axis=-1)
    np.testing.assert_array_equal(total_each_t, 900)
    assert int(res["tubes"][-1].sum()) > 100

    # 2. 变体积膨胀触发亚临界解聚：初始在 1 µm³ 内含 1 根 80-tile 短管（总浓度 ~133 nM > 110 nM），
    # 体积膨胀至 6 µm³ 后总浓度降至 ~22 nM << 110 nM，短管解聚消失回游离单体
    ts_exp = jnp.linspace(0.0, 1200.0, 41)
    vol_exp = 1.0 + 5.0 * (ts_exp / 300.0).clip(0.0, 1.0)
    tub_init = jnp.zeros((8,), dtype=jnp.int64).at[0].set(80)
    res_depoly = simulate_variable_volume_gillespie(
        jax.random.PRNGKey(99),
        ts_exp,
        vol_exp,
        jnp.int64(0),
        tub_init,
        jnp.array([0.0, 1200.0]),
        k_nuc=jnp.float64(0.0),
        n_nuc=jnp.float64(3.0),
        k_elong=jnp.float64(3.47e3),
        c_crit=jnp.float64(1.1e-4),
        k_join=jnp.float64(0.0),
        allow_nucleation=jnp.float64(0.0),
    )
    assert int(res_depoly["tubes"][-1].sum()) == 0
    assert int(res_depoly["monomers"][-1]) == 80


def test_minimal_vesiculation_default_conservation_lag_fusion_and_mode_switch():
    """验证默认精简 3 变量油酸 ODE (MinimalDeNovoVesiculation) 的守恒律、基质效应、Smoluchowski 解析解及模式切换。"""
    base = json.loads((ROOT / "configs" / "coassembly_minimal_macroscopic.json").read_text())
    ds = run(base)

    # 1. 两态脂质严格守恒 M(t) + L_ves(t) == 5.0 mM，且只含 3 个囊泡状态（无圆盘中间态与渗透冗余态）
    assert "env/bilayer_lipid" not in ds
    total_lipid = ds["env/micelle_lipid"].values + ds["ves/membrane_lipid"].values
    np.testing.assert_allclose(total_lipid, 5.0, rtol=1e-9)
    assert ds["env/micelle_lipid"].values[-1] == pytest.approx(0.15, abs=5e-3)

    # 2. 无种子滞后期 > 5 min，预存种子囊泡消除滞后期，且端到端可微
    ts = ds["t"].values
    t_peak_unseeded = ts[int(np.argmax(ds["ves/closure_flux"].values))]
    assert t_peak_unseeded > 300.0

    seeded = copy.deepcopy(base)
    a_lip_um2 = 0.15e-6
    a0 = np.pi * (1.6**2)
    seeded["state"]["ves/membrane_lipid"]["value"] = 1.0
    seeded["state"]["ves/conc"]["value"] = float(1e9 * 1.0 / (a0 / a_lip_um2))
    ds_seeded = run(seeded)
    half_level = 0.5 * (5.0 + 0.15)
    t50_unseeded = float(np.interp(half_level, ds["env/micelle_lipid"].values[::-1], ts[::-1]))
    t50_seeded = float(np.interp(half_level, ds_seeded["env/micelle_lipid"].values[::-1], ts[::-1]))
    assert t50_seeded < 0.45 * t50_unseeded

    prep = prepare(base)
    g = jax.grad(lambda k_m: prep.simulate({"k_mat": k_m})["ves/membrane_lipid"][-1])(jnp.asarray(0.0012))
    assert np.isfinite(float(g))

    # 3. 无胶束时精确退化为 Smoluchowski 碰撞融合解析解 C_ves(t) = C0 / (1 + k_fuse · C0 · t)
    fuse_cfg = copy.deepcopy(base)
    fuse_cfg["state"]["env/micelle_lipid"]["value"] = 0.0
    c0_pM = 80.0
    fuse_cfg["state"]["ves/membrane_lipid"]["value"] = float(c0_pM * 1e-9 * (a0 / a_lip_um2))
    fuse_cfg["state"]["ves/conc"]["value"] = c0_pM
    ds_fuse = run(fuse_cfg)
    k_fuse_pM = 2.0e6 * 1e-12
    np.testing.assert_allclose(ds_fuse["ves/conc"].values, c0_pM / (1.0 + k_fuse_pM * c0_pM * ts), rtol=1e-6)


def test_hybrid_m1_vs_m2_reproducibility_and_discriminating_signatures():
    """端到端混合模拟（默认精简版 + 备用完整版均可运行）：同一种子逐位复现，且 M1 与 M2 展现出预期物理判别特征。"""
    cfg = json.loads((ROOT / "configs" / "coassembly_oleate_nanotube.json").read_text())
    cfg["hybrid"]["n_vesicles"] = 160
    cfg["hybrid"]["n_bulk_boxes"] = 4

    r2_a = run_hybrid_coassembly(cfg, mechanism="M2_encapsulate")
    r2_b = run_hybrid_coassembly(cfg, mechanism="M2_encapsulate")
    assert r2_a.vesicle_ode_mode == "minimal"
    assert "env/bilayer_lipid" not in r2_a.bulk_ode
    np.testing.assert_array_equal(r2_a.metrics["total_tiles"], r2_b.metrics["total_tiles"])
    assert r2_a.overflow_count == 0

    # M2 下大囊泡 (2.8–10 µm) 的可见纳米管阳性率显著高于小囊泡 (1.0–1.8 µm)（Knowles 2011 体积标度）
    final_m2 = r2_a.summary[-1]
    assert final_m2["vis_frac_2.8_10.0um"] > final_m2["vis_frac_1.0_1.8um"] + 0.15
    # M2 严格受限于初始泊松包封单体池，极少出现 >1.5x 表观超浓缩
    assert final_m2["superconcentrated_fraction_gt1p5x"] < 0.03

    r1 = run_hybrid_coassembly(cfg, mechanism="M1_capture")
    assert r1.overflow_count == 0

    # 同时验证保留的完整 6 变量版配置亦可无缝运行
    cfg_full = json.loads((ROOT / "configs" / "coassembly_oleate_nanotube_full.json").read_text())
    cfg_full["hybrid"]["n_vesicles"] = 64
    r_full = run_hybrid_coassembly(cfg_full, mechanism="M2_encapsulate")
    assert r_full.vesicle_ode_mode == "full"
    assert "env/bilayer_lipid" in r_full.bulk_ode
    assert r_full.overflow_count == 0
