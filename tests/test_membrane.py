"""膜插件：对照解析解、守恒、平衡与梯度。"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.fused import solve, state_units
from core.units import WiringError
from plugins.membrane.physics import N_A
from plugins.membrane.process import (
    MicelleIncorporation,
    MinimalDeNovoVesiculation,
    OsmoticVolume,
    SizeSelectiveAggregation,
)

A0, M0, K, A_LIP = 0.0314, 1.0, 0.01, 1.5e-7
TS = jnp.linspace(0.0, 600.0, 61)


def incorporation(n_v):
    y0 = {"env/micelle_lipid": M0, "ves/area": A0}
    p = {"k_inc": jnp.asarray(K), "a_lipid": jnp.asarray(A_LIP), "n_vesicles": jnp.asarray(n_v)}
    return y0, p


def test_exponential_growth_without_depletion():
    y0, p = incorporation(n_v=0.0)
    ys = solve([MicelleIncorporation()], y0, p, TS)
    np.testing.assert_allclose(ys["ves/area"], A0 * np.exp(K * M0 * TS), rtol=1e-6)
    np.testing.assert_allclose(ys["env/micelle_lipid"], M0)


def test_logistic_growth_and_lipid_conservation():
    n_v = 2.875e18
    y0, p = incorporation(n_v)
    ys = solve([MicelleIncorporation()], y0, p, TS)
    beta = n_v / (A_LIP * N_A)  # mM / µm²
    total = ys["env/micelle_lipid"] + beta * ys["ves/area"]
    np.testing.assert_allclose(total, total[0], rtol=1e-9)

    # dA/dt = k (L − βA) A 的解析解
    L = M0 + beta * A0
    a_max = L / beta
    expected = a_max / (1 + (a_max / A0 - 1) * np.exp(-K * L * TS))
    np.testing.assert_allclose(ys["ves/area"], expected, rtol=1e-6)


def test_osmotic_relaxation_to_equilibrium():
    c_out, solute = 200.0, 0.1
    y0 = {"ves/volume": 3e-4, "ves/area": A0, "ves/solute": solute}
    p = {"P_f": jnp.asarray(10.0), "v_w": jnp.asarray(1.8e-5), "c_out": jnp.asarray(c_out)}
    ys = solve([OsmoticVolume()], y0, p, jnp.linspace(0.0, 20.0, 5))
    assert ys["ves/volume"][-1] == pytest.approx(solute / c_out, rel=1e-6)
    np.testing.assert_allclose(ys["ves/area"], A0)  # 没有过程写面积


def test_gradient_through_fused_solve_matches_finite_difference():
    y0, p = incorporation(n_v=2.875e18)
    ts = jnp.array([0.0, 200.0])

    def final_area(k):
        return solve([MicelleIncorporation()], y0, {**p, "k_inc": k}, ts)["ves/area"][-1]

    g = jax.grad(final_area)(jnp.asarray(K))
    h = 1e-6
    fd = (final_area(K + h) - final_area(K - h)) / (2 * h)
    assert jnp.isfinite(g)
    assert float(g) == pytest.approx(float(fd), rel=1e-4)


def test_unit_conflict_between_processes_rejected():
    class BadArea(MicelleIncorporation):
        name = "bad"
        inputs = {"ves/area": "nm**2"}
        outputs = {"ves/area": "nm**2"}

    with pytest.raises(WiringError, match="单位冲突"):
        state_units([MicelleIncorporation(), BadArea()])


def test_missing_initial_state_rejected():
    _, p = incorporation(0.0)
    with pytest.raises(WiringError, match="缺少字段"):
        solve([MicelleIncorporation()], {"ves/area": A0}, p, TS)


def test_size_selective_aggregation_analytic_solution_and_conservation():
    """对照 Stokes/DLVO 大粒径优先脱悬 (r_agg ∝ D² ∝ A) 的精确解析解与三池脂质守恒律。"""
    a_lip = 0.15e-6  # µm²
    d0 = 2.0  # µm
    a0 = np.pi * d0**2
    c0_pM = 100.0
    d_init = 6.0  # µm → Ā0 / A0 = 9.0
    a_bar0 = np.pi * d_init**2
    l0_mM = (c0_pM * 1e-9 * a_bar0) / a_lip
    k_agg = 2.0e-5  # 1/s
    ts = jnp.linspace(0.0, 7200.0, 37)

    # 1. 多分散 (σ > 0) 精确闭式解析解：
    # C(t) = C0 · (1 + (γ−1)·k_agg·(Ā0/A0)·t)^{−1/(γ−1)}, Ā(t) = Ā0 / (1 + (γ−1)·k_agg·(Ā0/A0)·t), γ = exp(4σ²)
    sigma = 0.45
    gamma = np.exp(4.0 * sigma**2)
    y0 = {"ves/membrane_lipid": l0_mM, "ves/conc": c0_pM, "env/aggregated_lipid": 0.0}
    p = {
        "k_agg": jnp.asarray(k_agg),
        "a_lipid": jnp.asarray(a_lip),
        "d0_ves": jnp.asarray(d0),
        "sigma_ln_d": jnp.asarray(sigma),
    }
    ys = solve([SizeSelectiveAggregation()], y0, p, ts, rtol=1e-11, atol=1e-15)
    denom = 1.0 + (gamma - 1.0) * k_agg * (a_bar0 / a0) * np.asarray(ts)
    c_exact = c0_pM * (denom ** (-1.0 / (gamma - 1.0)))
    l_exact = l0_mM * (denom ** (-gamma / (gamma - 1.0)))
    np.testing.assert_allclose(ys["ves/conc"], c_exact, rtol=1e-6)
    np.testing.assert_allclose(ys["ves/membrane_lipid"], l_exact, rtol=1e-6)
    np.testing.assert_allclose(ys["ves/membrane_lipid"] + ys["env/aggregated_lipid"], l0_mM, rtol=1e-12)
    # 大囊泡优先脱悬必须使在悬均面积随时间严格下降
    mean_area_end = float(ys["ves/membrane_lipid"][-1] * a_lip / (ys["ves/conc"][-1] * 1e-9))
    assert mean_area_end < 0.6 * a_bar0

    # 2. 单分散极限 (σ = 0)：指数衰减且均面积恒定不变
    ys_mono = solve([SizeSelectiveAggregation()], y0, {**p, "sigma_ln_d": jnp.asarray(0.0)}, ts, rtol=1e-11, atol=1e-15)
    c_mono_exact = c0_pM * np.exp(-k_agg * (a_bar0 / a0) * np.asarray(ts))
    np.testing.assert_allclose(ys_mono["ves/conc"], c_mono_exact, rtol=1e-7)
    np.testing.assert_allclose(ys_mono["ves/membrane_lipid"] / ys_mono["ves/conc"], l0_mM / c0_pM, rtol=1e-7)

    # 3. 与 MinimalDeNovoVesiculation 组合从 t=0 全零囊泡积分：总脂质 M + L_ves + L_agg ≡ M0 且梯度有限
    y0_comp = {"env/micelle_lipid": 5.0, "ves/membrane_lipid": 0.0, "ves/conc": 0.0, "env/aggregated_lipid": 0.0}
    p_comp = {
        **p,
        "cac": jnp.asarray(0.15),
        "k_nuc_v": jnp.asarray(1e-7),
        "n_nuc_v": jnp.asarray(2.0),
        "k_mat": jnp.asarray(2e-5),
        "k_inc": jnp.asarray(2e-5),
        "k_fuse": jnp.asarray(1e-5),
    }
    procs = [MinimalDeNovoVesiculation(), SizeSelectiveAggregation()]
    ys_comp = solve(procs, y0_comp, p_comp, jnp.linspace(0.0, 86400.0, 25), rtol=1e-10, atol=1e-14)
    tot_lip = ys_comp["env/micelle_lipid"] + ys_comp["ves/membrane_lipid"] + ys_comp["env/aggregated_lipid"]
    np.testing.assert_allclose(tot_lip, 5.0, rtol=1e-9)
    g = jax.grad(lambda ka: solve(procs, y0_comp, {**p_comp, "k_agg": ka}, jnp.array([0.0, 36000.0]))["ves/conc"][-1])(
        jnp.asarray(k_agg)
    )
    assert np.isfinite(float(g)) and float(g) < 0.0
