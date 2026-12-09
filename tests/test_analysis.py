"""分析层：先验变换、似然、参数找回、profile 分类。用小问题保证测试快。"""

import copy
import json

import jax.numpy as jnp
import numpy as np
import pytest

from analysis.fit import CHI2_1_95, Fitter, classify_profile
from analysis.priors import Transform
from analysis.problem import ROOT, InferenceProblem
from analysis.synthetic import generate
from core.run import prepare


@pytest.mark.parametrize("t,theta", [
    (Transform("a", "lognormal", np.log10(0.01), 1.0), 0.037),
    (Transform("b", "normal", 4e-9, 5e-10), 3.3e-9),
    (Transform("c", "uniform", 0.4, 0.707), 0.55),
])
def test_transform_roundtrip(t, theta):
    assert float(t.to_theta(t.to_z(theta))) == pytest.approx(theta, rel=1e-12)


def test_uniform_transform_respects_bounds():
    t = Transform("c", "uniform", 0.4, 0.707)
    assert 0.4 < float(t.to_theta(-30.0)) < float(t.to_theta(30.0)) < 0.707 + 1e-15
    with pytest.raises(ValueError):
        t.to_z(0.8)


def small_problem(fit=("k_inc",)):
    cfg = json.loads((ROOT / "configs/phase1_synthetic_fit.json").read_text())
    cfg = copy.deepcopy(cfg)
    cfg["fit"] = list(fit)
    cfg["experiments"] = cfg["experiments"][:1]
    cfg["observations"]["obs/turbidity_od"]["every"]["value"] = 60
    return InferenceProblem(cfg)


def test_osmotic_exclusion_is_exact():
    """配置中去掉渗透过程的理由：体积始终处于渗透平衡，渗透项恒为零。

    差异只来自积分误差：随容差收紧同步缩小（rtol 1e-8 → 1e-12：6e-5 → 1e-7），
    与同一模型换求解器的差异同量级。
    """
    cfg = json.loads((ROOT / "configs/phase1_population.json").read_text())
    cfg["solver"] = {"rtol": 1e-11, "atol": 1e-16}
    full = prepare(cfg)
    fast = prepare(cfg)
    fast.processes = [p for p in fast.processes if p.name != "membrane.sectional_osmotic"]
    ts = jnp.linspace(0.0, 1200.0, 13)
    a, b = full.simulate(ts=ts), fast.simulate(ts=ts)
    for key in ("obs/turbidity_od", "obs/dls_z_average_nm"):
        np.testing.assert_allclose(a[key], b[key], rtol=1e-9)
    for key in ("pop/n", "pop/volume"):  # 近乎空的档只差积分误差：按字段量级比较
        scale = float(np.max(np.abs(a[key])))
        np.testing.assert_allclose(a[key], b[key], rtol=1e-5, atol=1e-9 * scale)


def test_fitter_sees_new_data_after_set_data():
    """回归：同一个 Fitter 在 set_data 换数据后必须用新数据（jit 不能把旧数据固化为常量）。"""
    prob = small_problem()
    truth = prob.default_theta()
    fitter = Fitter(prob)
    z = prob.z_from_theta(truth)
    values = []
    for seed in (3, 4):
        prob.set_data(generate(prob, truth, seed=seed))
        v_fit, _ = fitter.vg_lik(z)
        v_direct = -float(prob.loglik({k: jnp.asarray(v) for k, v in truth.items()}))
        assert v_fit == pytest.approx(v_direct, rel=1e-6)  # jit 与非 jit 的自适应求解有 ~1e-9 差异
        values.append(v_fit)
    assert values[0] != values[1]


def test_mle_recovers_k_inc_and_profile_is_identifiable():
    prob = small_problem()
    truth = {**prob.default_theta(), "k_inc": 0.02}
    prob.set_data(generate(prob, truth, seed=3))
    fitter = Fitter(prob)
    m = fitter.map()
    mle = fitter.mle(m.z)
    assert mle.success
    assert mle.theta["k_inc"] == pytest.approx(0.02, rel=0.3)  # 单组实验、稀疏采样：不确定度约 ±20%
    # MLE 的似然不应低于真值处的似然
    assert -mle.objective >= float(prob.loglik({k: jnp.asarray(v) for k, v in truth.items()})) - 1e-6

    prof = fitter.profile(mle, 0, np.linspace(-0.3, 0.3, 7))
    assert prof["delta"].min() == pytest.approx(0.0, abs=1e-4)
    idf = classify_profile("k_inc", prof)
    assert idf.status == "identifiable"
    assert idf.ci_low < 0.02 < idf.ci_high  # 真值落在 95% profile 置信区间内


def test_classify_flat_profile_as_non_identifiable():
    prof = {"theta": np.linspace(1, 2, 9), "delta": np.full(9, 0.5) - np.eye(9)[4] * 0.5}
    assert classify_profile("x", prof).status == "practically_non_identifiable"
    prof = {"theta": np.linspace(1, 2, 9), "delta": 40 * (np.linspace(1, 2, 9) - 1.5) ** 2}
    idf = classify_profile("y", prof)
    assert idf.status == "identifiable"
    assert idf.ci_low == pytest.approx(1.5 - np.sqrt(CHI2_1_95 / 40), abs=0.02)


def test_fitting_requires_prior():
    cfg = json.loads((ROOT / "configs/phase1_synthetic_fit.json").read_text())
    cfg["fit"] = ["nu_width"]
    with pytest.raises(Exception, match="没有先验"):
        InferenceProblem(cfg)
