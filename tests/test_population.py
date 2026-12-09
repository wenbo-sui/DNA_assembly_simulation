"""分档群体平衡：解析解、守恒、与平均场一致、端到端。"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.fused import solve
from core.params import ParamRegistry
from core.run import run
from core.units import WiringError
from plugins.membrane.physics import N_A
from plugins.membrane.process import (
    MicelleIncorporation,
    SectionalMicelleIncorporation,
    SectionalOsmoticVolume,
)
from plugins.population.init import lognormal_vesicles
from plugins.population.physics import NU_CAP_RAMP, NU_FISSION_MAX, fission_rate
from plugins.population.process import BinaryFission

M = 4  # bins_per_halving
A_LIP, C_OUT, K = 1.5e-7, 200.0, 0.01
REG = ParamRegistry.from_dict({
    "a_lipid": {"value": A_LIP, "unit": "um**2", "source": "estimate"},
    "c_out": {"value": C_OUT, "unit": "mM", "source": "estimate"},
})


def population(lipid_mM=1.0, below=4, above=4, sigma=0.2):
    raw = lognormal_vesicles(REG, 100, sigma, lipid_mM, M, below, above)
    return {k: v for k, (v, _) in raw.items()}


def p(**kw):
    base = dict(k_inc=K, a_lipid=A_LIP, P_f=10.0, v_w=1.8e-5, c_out=C_OUT,
                f_max=0.05, nu_c=0.6, nu_width=0.05, fission_asymmetry=0.5, fission_leak=0.0)
    base.update(kw)
    return {k: jnp.asarray(v) for k, v in base.items()}


def totals(ys):
    n = ys["pop/n"]
    area = ys["pop/area"] * np.exp(np.asarray(ys["pop/log_shift"]))[..., None]
    return {
        "number": n.sum(-1),
        "area": (n * area).sum(-1),
        "volume": ys["pop/volume"].sum(-1),
        "solute": ys["pop/solute"].sum(-1),
    }


def test_initializer_matches_lipid_and_osmotic_balance():
    y = population(lipid_mM=1.0)
    lipid = (y["pop/n"] * y["pop/area"]).sum() / A_LIP / N_A
    assert lipid == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(y["pop/solute"] / y["pop/volume"], C_OUT)


def test_growth_conserves_lipid_number_volume_and_matches_mean_field():
    """生长：脂质、数目、体积、溶质守恒；分布刚性平移；平均面积与平均场逻辑斯蒂解完全一致。"""
    y0 = {**population(), "env/micelle_lipid": 1.0}
    ts = jnp.linspace(0.0, 1200.0, 31)
    ys = solve([SectionalMicelleIncorporation()], y0, p(), ts)
    tot = totals(ys)

    lipid = ys["env/micelle_lipid"] + tot["area"] / A_LIP / N_A
    np.testing.assert_allclose(lipid, lipid[0], rtol=1e-7)  # 在求解器容差内守恒
    for key in ("number", "volume", "solute"):
        np.testing.assert_allclose(tot[key], tot[key][0], rtol=1e-9)
    np.testing.assert_allclose(ys["pop/n"][-1], y0["pop/n"], rtol=1e-12)  # 移动网格：无数值扩散
    assert float(ys["pop/log_shift"][-1]) == pytest.approx(np.log(2.0), rel=1e-6)  # 1 mM + 1 mM → 面积翻倍

    # 平均场：以平均面积为代表囊泡、以总数为数密度
    n_v = float(tot["number"][0])
    a_mean0 = float(tot["area"][0]) / n_v
    mf = solve(
        [MicelleIncorporation()],
        {"env/micelle_lipid": 1.0, "ves/area": a_mean0},
        p(n_vesicles=n_v), ts,
    )
    np.testing.assert_allclose(tot["area"] / tot["number"], mf["ves/area"], rtol=1e-6)


def deflated(y, n0, nu):
    """把各档设为给定 ν 的囊泡（体积按 ν 缩小），溶质保持渗透平衡。"""
    v_each = nu * y["pop/area"] ** 1.5 / (6 * np.sqrt(np.pi))
    return {**y, "pop/n": n0, "pop/volume": n0 * v_each, "pop/solute": n0 * v_each * C_OUT}


def test_fission_number_follows_analytic_solution():
    """所有囊泡在 [m, 2m) 档、ν = 0.5 且速率饱和：N(t) = N0 (2 − e^{−f t})；面积、体积、溶质守恒。"""
    y = population(below=1, above=1, sigma=0.3)
    n0 = np.zeros_like(y["pop/n"])
    n0[M:2 * M] = y["pop/n"][M:2 * M]
    y0 = deflated(y, n0, 0.5)

    f = 0.05
    ts = jnp.linspace(0.0, 60.0, 13)
    # ν_c 远大于 1 → sigmoid ≈ 1，速率恒为 f
    ys = solve([BinaryFission(M)], y0, p(f_max=f, nu_c=100.0, nu_width=1.0), ts)
    tot = totals(ys)
    np.testing.assert_allclose(tot["number"], n0.sum() * (2 - np.exp(-f * np.asarray(ts))), rtol=1e-6)
    for key in ("area", "volume", "solute"):
        np.testing.assert_allclose(tot[key], tot[key][0], rtol=1e-9)


def test_daughters_have_sqrt2_higher_reduced_volume():
    y = population(below=2, above=2)
    i = 2 * M
    n0 = np.zeros_like(y["pop/n"]); n0[i] = 1e18
    y0 = deflated(y, n0, 0.5)
    ys = solve([BinaryFission(M)], y0, p(nu_c=100.0, nu_width=1.0), jnp.array([0.0, 200.0]))
    n_d, vol_d = ys["pop/n"][-1, i - M], ys["pop/volume"][-1, i - M]
    nu_d = 6 * np.sqrt(np.pi) * (vol_d / n_d) / y["pop/area"][i - M] ** 1.5
    assert nu_d == pytest.approx(0.5 * np.sqrt(2), rel=1e-9)


def test_fission_forbidden_when_daughters_would_exceed_sphere():
    """ν ≥ 1/√2 时速率为 0，下方 δ 内连续过渡到满值。"""
    nu = jnp.array([NU_FISSION_MAX - NU_CAP_RAMP, NU_FISSION_MAX - NU_CAP_RAMP / 2,
                    NU_FISSION_MAX, NU_FISSION_MAX + 1e-9, 0.9])
    r = fission_rate(nu, 1.0, 100.0, 1.0)  # ν_c 很大：判据本身总是“分裂”
    assert float(r[0]) == pytest.approx(1.0, rel=1e-6)
    assert float(r[1]) == pytest.approx(0.5, rel=1e-6)
    np.testing.assert_array_equal(r[2:], 0.0)


def test_sectional_osmotic_equilibrium():
    y = population()
    y0 = {**y, "pop/volume": y["pop/volume"] * 0.8}  # 偏离平衡
    ys = solve([SectionalOsmoticVolume()], y0, p(), jnp.linspace(0.0, 30.0, 4))
    np.testing.assert_allclose(ys["pop/volume"][-1], y["pop/solute"] / C_OUT, rtol=1e-6)


def test_fission_rejects_mismatched_grid():
    y0 = population()
    with pytest.raises(WiringError, match="bins_per_halving"):
        solve([BinaryFission(3)], y0, p(), jnp.array([0.0, 1.0]))


def test_gradient_wrt_fission_parameters_is_finite_and_correct():
    y0 = {**population(), "env/micelle_lipid": 1.0}
    procs = [SectionalMicelleIncorporation(), SectionalOsmoticVolume(), BinaryFission(M)]
    ts = jnp.array([0.0, 300.0])

    def final_number(nu_c):
        # 梯度精度受求解容差限制：默认 rtol=1e-8 时误差约 0.2%，推断时应收紧
        return solve(procs, y0, p(nu_c=nu_c), ts, rtol=1e-11, atol=1e-16)["pop/n"][-1].sum()

    g = jax.grad(final_number)(jnp.asarray(0.6))
    h = 1e-5
    fd = (final_number(0.6 + h) - final_number(0.6 - h)) / (2 * h)
    assert np.isfinite(float(g)) and float(g) > 0  # 阈值越高，分裂越多
    assert float(g) == pytest.approx(float(fd), rel=1e-3)


def test_population_run_end_to_end(population_config):
    ds = run(population_config)
    assert ds["pop/n"].dims == ("t", "pop/bin")

    lipid = ds["env/micelle_lipid"] + ds["pop/membrane_lipid"]
    np.testing.assert_allclose(lipid, 2.0, rtol=1e-8)
    np.testing.assert_allclose(ds["pop/volume"].sum("pop/bin"), ds["pop/volume"][0].sum(), rtol=1e-6)

    number = ds["pop/number"].values
    mean_nu = ds["pop/mean_nu"].values
    assert number[-1] > 1.5 * number[0]          # 分裂显著增加了数目
    assert mean_nu.max() <= 1.0 + 1e-9            # 任何时刻都不超过球形
    assert mean_nu.min() < 0.75                   # 生长先压低 ν
    assert mean_nu[-1] > 2**-1.5 + 0.1            # 分裂使 ν 高于“只生长不分裂”的 0.354
    assert float(ds["pop/edge_fraction"].max()) < 1e-4


@pytest.mark.parametrize("phi,leak", [(0.5, 0.0), (0.3, 0.0), (0.2, 0.25), (0.5, 0.4)])
def test_asymmetric_leaky_fission_conservation(phi, leak):
    """一次分裂：数目 +1、面积守恒；体积与溶质乘以 (1 − ε)；子囊泡面积的期望 = φA 与 (1 − φ)A。"""
    from plugins.population.physics import binary_fission
    y = population(below=6, above=2)
    area = jnp.asarray(y["pop/area"])
    i = 6 * M
    n = jnp.zeros_like(area).at[i].set(1.0)
    v_each = 0.3 * area**1.5 / (6 * np.sqrt(np.pi))  # ν = 0.3：低于任何上限
    vol, sol = n * v_each, n * v_each * C_OUT
    dn, dv, ds = binary_fission(n, vol, sol, area, 1.0, 100.0, 1.0, M, phi, leak)
    assert float(dn.sum()) == pytest.approx(1.0, rel=1e-12)
    assert float((dn * area).sum()) == pytest.approx(0.0, abs=1e-12 * float(area[i]))
    assert float(dv.sum()) == pytest.approx(-leak * float(vol[i]), abs=1e-12 * float(vol[i]))
    assert float(ds.sum()) == pytest.approx(-leak * float(sol[i]), abs=1e-12 * float(sol[i]))
    gained = jnp.where(jnp.arange(area.size) < i, dn, 0.0)
    assert float((gained * area).sum()) == pytest.approx(float(area[i]), rel=1e-12)


def test_asymmetric_fission_cap():
    from plugins.population.physics import fission_cap
    assert float(fission_cap(0.5, 0.0)) == pytest.approx(NU_FISSION_MAX)
    assert float(fission_cap(0.25, 0.0)) == pytest.approx(0.5)
    assert float(fission_cap(0.25, 0.5)) == pytest.approx(1.0)
