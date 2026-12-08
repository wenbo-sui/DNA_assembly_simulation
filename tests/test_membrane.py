"""膜插件：对照解析解、守恒、平衡与梯度。"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.fused import solve, state_units
from core.units import WiringError
from plugins.membrane.physics import N_A
from plugins.membrane.process import MicelleIncorporation, OsmoticVolume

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
