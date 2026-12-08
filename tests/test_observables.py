"""观测模型：光学解析极限、求积收敛、DLS 累积量、噪声模型与端到端趋势。"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.run import run
from observables import optics
from observables.dls import dls_summary
from observables.noise import lognormal_loglik, proportional_gaussian_loglik
from observables.turbidity import turbidity_od

RI_W, RI_M, D = 1.333, 1.45, 4e-9
PARAMS = {"ri_medium": jnp.asarray(RI_W), "ri_membrane": jnp.asarray(RI_M), "d_membrane": jnp.asarray(D)}
K400 = float(optics.wavenumber(400e-9, RI_W))


def sphere_area(radius_m):
    return 4 * np.pi * radius_m**2


def test_shell_form_factor_limits():
    r = 50e-9
    assert float(optics.shell_form_factor(0.0, r)) == pytest.approx(1.0)
    assert float(optics.shell_form_factor(np.pi / r, r)) == pytest.approx(0.0, abs=1e-30)


def test_small_vesicle_limit_matches_rayleigh_rgd():
    """qR ≪ 1 时 P → 1，C = k⁴(m−1)²V²/(4π²) · 8π/3；该式在 m → 1 时等于 Rayleigh 公式。"""
    r = 2e-9
    a = sphere_area(r)
    m = RI_M / RI_W
    c = float(optics.shell_cross_section(jnp.asarray(r), jnp.asarray(a), K400, m, D))
    expected = K400**4 * (m - 1) ** 2 * (a * D) ** 2 / (4 * np.pi**2) * 8 * np.pi / 3
    assert c == pytest.approx(expected, rel=1e-4)


def test_rgd_reduces_to_rayleigh_for_small_solid_sphere():
    """检查前因子：实心小球的 RGD 截面等于 Rayleigh 截面在 m → 1 的极限。"""
    a, m = 5e-9, 1.001
    v = 4 / 3 * np.pi * a**3
    rgd = float(optics.rgd_prefactor(K400, m, v)) * 8 * np.pi / 3
    rayleigh = 8 * np.pi / 3 * K400**4 * a**6 * ((m**2 - 1) / (m**2 + 2)) ** 2
    assert rgd == pytest.approx(rayleigh, rel=2e-3)  # 差别为 O(m−1)


def test_quadrature_converged_for_large_vesicles(monkeypatch):
    r = 1e-6
    a = sphere_area(r)
    m = RI_M / RI_W
    c64 = float(optics.shell_cross_section(jnp.asarray(r), jnp.asarray(a), K400, m, D))
    x, w = (jnp.asarray(v) for v in np.polynomial.legendre.leggauss(512))
    monkeypatch.setattr(optics, "GL_X", x)
    monkeypatch.setattr(optics, "GL_W", w)
    c512 = float(optics.shell_cross_section(jnp.asarray(r), jnp.asarray(a), K400, m, D))
    assert c64 == pytest.approx(c512, rel=1e-8)


def test_turbidity_linear_in_number_and_lowered_by_fission():
    area_um2 = jnp.array([sphere_area(50e-9), sphere_area(50e-9 / np.sqrt(2))]) * 1e12
    one_big = turbidity_od(jnp.array([1e18, 0.0]), area_um2, PARAMS, 400e-9, 0.01)
    two_big = turbidity_od(jnp.array([2e18, 0.0]), area_um2, PARAMS, 400e-9, 0.01)
    assert float(two_big) == pytest.approx(2 * float(one_big), rel=1e-12)
    # 同样的膜脂分成两倍数目、一半面积的囊泡：散射物质量 ∝ A，C ∝ A² → 浊度下降
    split = turbidity_od(jnp.array([0.0, 2e18]), area_um2, PARAMS, 400e-9, 0.01)
    assert 0.5 * float(one_big) < float(split) < float(one_big)


def test_turbidity_magnitude_is_plausible():
    """1 mM 油酸、100 nm 囊泡、1 cm 光程、400 nm：OD 应在 0.01–0.5 之间。"""
    a_um2 = sphere_area(50e-9) * 1e12
    n = 1.0 * 6.02214076e23 / (a_um2 / 1.5e-7)  # 1 mM 膜脂 → 囊泡数密度（1/m³）
    od = float(turbidity_od(jnp.array([n]), jnp.array([a_um2]), PARAMS, 400e-9, 0.01))
    assert 0.01 < od < 0.5


def test_dls_monodisperse_and_bidisperse():
    theta = np.deg2rad(173.0)
    a = jnp.array([sphere_area(30e-9), sphere_area(60e-9)]) * 1e12
    mono = dls_summary(jnp.array([1e18, 0.0]), a, PARAMS, 633e-9, theta)
    assert float(mono["z_average_nm"]) == pytest.approx(60.0, rel=1e-12)
    assert float(mono["pdi"]) == pytest.approx(0.0, abs=1e-12)

    bi = dls_summary(jnp.array([1e18, 1e18]), a, PARAMS, 633e-9, theta)
    q = float(optics.scattering_vector(optics.wavenumber(633e-9, RI_W), theta))
    d = np.array([60.0, 120.0])
    w = np.array([1.0, 16.0]) * np.sinc(q * d / 2e9 / np.pi) ** 2  # A² ∝ D⁴
    z = w.sum() / (w / d).sum()
    pdi = (w / d**2).sum() * w.sum() / (w / d).sum() ** 2 - 1
    assert float(bi["z_average_nm"]) == pytest.approx(z, rel=1e-10)
    assert float(bi["pdi"]) == pytest.approx(pdi, rel=1e-8)
    np.testing.assert_allclose(bi["intensity"].sum(), 1.0)


def test_noise_models_peak_at_model():
    m = jnp.array([0.1, 0.2])
    ll = lambda d: float(proportional_gaussian_loglik(m, d, 0.05, 1e-3))
    assert ll(m) > ll(m * 1.02)
    lln = lambda d: float(lognormal_loglik(jnp.array([100.0]), jnp.array([d]), 0.05))
    assert lln(100.0) > lln(110.0) and lln(100.0) > lln(90.0)


def test_turbidity_gradient_wrt_membrane_index():
    a_um2 = jnp.array([sphere_area(50e-9) * 1e12])
    f = lambda ri: turbidity_od(jnp.array([1e18]), a_um2, {**PARAMS, "ri_membrane": ri}, 400e-9, 0.01)
    g = float(jax.grad(f)(jnp.asarray(RI_M)))
    m = RI_M / RI_W
    assert g == pytest.approx(float(f(RI_M)) * 2 / (RI_W * (m - 1)), rel=1e-8)  # OD ∝ (m−1)²


def test_observables_end_to_end(population_config):
    ds = run(population_config)
    od = ds["obs/turbidity_od"].values
    z = ds["obs/dls_z_average_nm"].values
    assert 0.01 < od[0] < 0.5
    assert od.max() > od[0]            # 生长使浊度上升
    assert od[-1] < od.max()           # 分裂使浊度回落
    assert z[0] > 100.0                # 强度加权偏向大粒径（中位直径 100 nm）
    assert z[-1] < z[0]                # 溶质不透膜：分裂后粒径变小
    assert ds["obs/dls_intensity"].dims == ds["pop/n"].dims == ("t", "pop/bin")
    np.testing.assert_allclose(ds["obs/dls_intensity"].sum("pop/bin"), 1.0)
