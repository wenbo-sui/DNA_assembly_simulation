"""显微镜观测模型与数据转换。"""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from analysis.microscopy_data import to_counts
from observables.microscopy import microscopy_expectation, projected_size, spherocylinder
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
