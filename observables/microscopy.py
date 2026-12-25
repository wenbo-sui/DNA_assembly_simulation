"""显微镜观测模型：每个时间点重新取样、拍若干视野、逐个测量看得见的囊泡。

模型给出每个时间点“被看到并测量到”的囊泡在 (等效直径, 长宽比) 二维格子上的概率，
以及每个视野的期望计数。数据是这些格子里的计数和每个视野的计数（见 analysis/microscopy_data.py）。

形状：等面积、等体积的“球柱体”（圆柱 + 两端半球），平躺成像：
    长 = L + 2r，宽 = 2r，投影面积 = πr² + 2rL，等效直径 = √(4·投影面积/π)。
由 A、V 解出 r 的闭式解：r = 2 r_s cos((arccos(−ν) − 2π)/3)，r_s = √(A/4π)。
ν = 1 时为球；ν → 0 时 r → 0（无限细的管）。

近似：同一档的囊泡共享平均 ν（矩封闭），形状的分散只来自不同档与测量误差；
不考虑多层囊泡和聚集体；丝状囊泡宽度低于分辨率时，测到的宽度实际被分辨率限制（未建模）。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from core.process import Params, State
from plugins.membrane.physics import N_A
from plugins.population.grid import POP_UNITS, current_area, safe_ratio
from plugins.population.physics import bin_reduced_volume

# 覆盖 [-9.5, +9.5] 的 576 点均匀中点高斯求积（Δξ ≈ 0.033 << meas_sigma_d）：
# 避免 128 点 Gauss–Hermite 在大 σ_ln_d (≥ 0.8) 下因尾部节点间距 ~0.16–0.22 > meas_sigma_d 产生分格梳状伪影，
# 同时在 |ξ|=9.5 处 φ(ξ) < 10⁻²⁰，对光滑对数矩具有 ~10⁻¹⁴ 谱精度。
_QUAD_HALF = 9.5
_QUAD_N = 576
_QUAD_DX = (2.0 * _QUAD_HALF) / _QUAD_N
_QUAD_XI_NP = -_QUAD_HALF + (np.arange(_QUAD_N, dtype=np.float64) + 0.5) * _QUAD_DX
_QUAD_W_NP = np.exp(-0.5 * _QUAD_XI_NP**2) * (_QUAD_DX / np.sqrt(2.0 * np.pi))
_QUAD_W_NP /= _QUAD_W_NP.sum()
_GH_XI = jnp.asarray(_QUAD_XI_NP, dtype=jnp.float64)
_GH_W = jnp.asarray(_QUAD_W_NP, dtype=jnp.float64)


def spherocylinder(area: Array, nu: Array) -> tuple[Array, Array]:
    """返回 (半径 r, 圆柱段长度 L)，与 area 同单位体系（面积 µm² → 长度 µm）。"""
    r_s = jnp.sqrt(area / (4.0 * jnp.pi))
    # 球附近 r(ν) 有 √(1−ν) 型奇点，dr/dν 在 ν = 1 处发散；t = 0 的球形囊泡与参数无关，
    # 反向传播会出现 0·∞ = NaN。上限留 1e-6 的余量使导数有限，对结果的影响可以忽略。
    nu = jnp.clip(nu, 1e-6, 1.0 - 1e-6)
    r = 2.0 * r_s * jnp.cos((jnp.arccos(-nu) - 2.0 * jnp.pi) / 3.0)
    length = jnp.clip((area - 4.0 * jnp.pi * r**2) / (2.0 * jnp.pi * r), 0.0, None)
    return r, length


def projected_size(area: Array, nu: Array) -> tuple[Array, Array]:
    """平躺成像时的 (等效直径, 长宽比)。"""
    r, length = spherocylinder(area, nu)
    proj = jnp.pi * r**2 + 2.0 * r * length
    return jnp.sqrt(4.0 * proj / jnp.pi), 1.0 + length / (2.0 * r)


def _lognormal_cell_probs(center: Array, edges: Array, sigma_log: Array) -> Array:
    """真实值为 center、乘性对数正态测量误差下，落入各区间 [edges[k], edges[k+1]) 的概率。"""
    z = (jnp.log(edges) - jnp.log(center)[..., None]) / sigma_log
    cdf = jax.scipy.stats.norm.cdf(z)
    return cdf[..., 1:] - cdf[..., :-1]


def microscopy_expectation(
    n: Array, volume: Array, area: Array, params: Params,
    diameter_edges: Array, aspect_edges: Array,
) -> tuple[Array, Array]:
    """返回 (格子概率 [..., Nd·Na]，每个视野的期望检测数 [...])。

    检测概率 p_det(d) = sigmoid((d − d_min)/d_width)；测量误差：直径和长宽比各自对数正态。
    超出直径区间两端的测量值不计入格子（视为未被测量），概率按落入格子的部分重新归一化。
    """
    nu = bin_reduced_volume(n, volume, area)
    d_eq, aspect = projected_size(area, nu)
    p_det = jax.nn.sigmoid((d_eq - params["det_d_min"]) / params["det_d_width"])
    weight = n * p_det  # 每 m³ 悬液中被检测到的囊泡

    pd = _lognormal_cell_probs(d_eq, diameter_edges, params["meas_sigma_d"])  # [..., bins, Nd]
    pa = _lognormal_cell_probs(aspect, aspect_edges, params["meas_sigma_ar"])  # [..., bins, Na]
    cells = jnp.einsum("...b,...bi,...bj->...ij", weight, pd, pa)
    cells = cells.reshape(cells.shape[:-2] + (-1,))
    in_window = cells.sum(axis=-1)
    prob = safe_ratio(cells, in_window[..., None], 0.0)
    expected_per_field = in_window * params["field_volume"]
    return prob, expected_per_field


class Microscopy:
    """仪器设置（直径与长宽比的分格）是配置；检测阈值、测量误差、单视野取样体积是参数。"""

    name = "observable.microscopy"
    parameters = {
        "det_d_min": "um", "det_d_width": "um",
        "meas_sigma_d": "dimensionless", "meas_sigma_ar": "dimensionless",
        "field_volume": "m**3",
    }
    inputs = dict(POP_UNITS)
    outputs: dict[str, str] = {}
    differentiable = True
    derived_units = {"obs/micro_prob": "dimensionless", "obs/micro_count": "dimensionless"}
    derived_dims = {"obs/micro_prob": "obs/micro_cell"}

    def __init__(self, diameter_edges_um: list[float], aspect_edges: list[float]):
        self.diameter_edges = jnp.asarray(np.asarray(diameter_edges_um, dtype=np.float64))
        self.aspect_edges = jnp.asarray(np.asarray(aspect_edges, dtype=np.float64))
        if not (np.all(np.diff(self.diameter_edges) > 0) and np.all(np.diff(self.aspect_edges) > 0)):
            raise ValueError("分格边界必须严格递增")
        if float(self.aspect_edges[0]) > 1.0:
            raise ValueError("长宽比分格必须从 ≤ 1 开始")

    @property
    def n_cells(self) -> int:
        return (len(self.diameter_edges) - 1) * (len(self.aspect_edges) - 1)

    def rhs(self, state: State, params: Params) -> State:
        return {}

    def timescale(self, state: State, params: Params):
        return jnp.inf

    def derived(self, state: State, params: Params) -> State:
        prob, count = microscopy_expectation(
            state["pop/n"], state["pop/volume"], current_area(state), params,
            self.diameter_edges, self.aspect_edges,
        )
        return {"obs/micro_prob": prob, "obs/micro_count": count}


def de_novo_microscopy_expectation(
    ves_lipid_mM: Array,
    ves_conc_pM: Array,
    params: Params,
    diameter_edges: Array,
) -> tuple[Array, Array, Array]:
    """宏观自发成囊矩模型 (MinimalDeNovoVesiculation / DeNovoVesiculation) 的显微镜观测期望。

    由总囊泡膜脂 L_ves (mM) 与总囊泡摩尔浓度 C_ves (pM) 得到总囊泡数密度 N_ves 与均面积 Ā，
    假定囊泡真实直径服从严格保持总膜面积守恒的对数正态多分散分布：
        ln D ~ N(ln d_med, σ_ln_d²)，其中 d_med = √(Ā/π) · exp(−σ_ln_d²)，使得 E[πD²] ≡ Ā。
    经 [-9.5, +9.5] 区间 576 点均匀中点高斯求积通过检测阈值 sigmoid((D − det_d_min)/det_d_width) 与对数正态测量误差，
    返回 (直径分格概率 [..., Nd], 每视野期望检测数 [...], 被检测囊泡的期望测量直径 µm [...])。
    """
    n_total = jnp.clip(ves_conc_pM, 0.0, None) * 1e-9 * N_A
    area_total = jnp.clip(ves_lipid_mM, 0.0, None) * params["a_lipid"] * N_A
    a0 = jnp.pi * params["d0_ves"] ** 2
    n_reg = 1e3  # 1/m³ 极小正则项，使 t=0 零囊泡极限下均面积平滑收敛至 π·d0² 且梯度有限
    mean_area = (area_total + n_reg * a0) / (n_total + n_reg)
    d_rms = jnp.sqrt(jnp.maximum(mean_area, 1e-12) / jnp.pi)

    sigma_pop = params["sigma_ln_d"]
    d_med = d_rms * jnp.exp(-(sigma_pop**2))
    d_q = d_med[..., None] * jnp.exp(sigma_pop * _GH_XI)  # [..., Q]
    p_det_q = jax.nn.sigmoid((d_q - params["det_d_min"]) / params["det_d_width"])
    pd_q = _lognormal_cell_probs(d_q, diameter_edges, params["meas_sigma_d"])  # [..., Q, Nd]

    w_det_q = _GH_W * p_det_q
    unnorm_cells = jnp.einsum("...q,...qi->...i", w_det_q, pd_q)
    p_in_window = unnorm_cells.sum(axis=-1)
    uniform_fallback = 1.0 / unnorm_cells.shape[-1]
    prob = safe_ratio(unnorm_cells, p_in_window[..., None], uniform_fallback)
    expected_per_field = n_total * p_in_window * params["field_volume"]

    sigma_m = params["meas_sigma_d"]
    mean_meas_factor = jnp.exp(0.5 * sigma_m**2)
    z_lo_m1 = (jnp.log(diameter_edges[0]) - jnp.log(d_q)) / sigma_m - sigma_m
    z_hi_m1 = (jnp.log(diameter_edges[-1]) - jnp.log(d_q)) / sigma_m - sigma_m
    tilted_win_q = jax.scipy.stats.norm.cdf(z_hi_m1) - jax.scipy.stats.norm.cdf(z_lo_m1)
    mean_det_d = safe_ratio(
        jnp.sum(w_det_q * tilted_win_q * d_q, axis=-1) * mean_meas_factor,
        p_in_window,
        d_med * mean_meas_factor,
    )
    return prob, expected_per_field, mean_det_d


class DeNovoMicroscopy:
    """对接宏观油酸自发成囊 ODE（精简 3 变量或完整 6 变量）的配对 T/F 圆拟合显微镜观测 Step。"""

    name = "observable.de_novo_microscopy"
    parameters = {
        "a_lipid": "um**2",
        "d0_ves": "um",
        "sigma_ln_d": "dimensionless",
        "det_d_min": "um",
        "det_d_width": "um",
        "meas_sigma_d": "dimensionless",
        "field_volume": "m**3",
    }
    inputs = {"ves/membrane_lipid": "mM", "ves/conc": "pM"}
    outputs: dict[str, str] = {}
    differentiable = True
    derived_units = {
        "obs/micro_prob": "dimensionless",
        "obs/micro_count": "dimensionless",
        "obs/micro_mean_diameter_um": "um",
    }
    derived_dims = {"obs/micro_prob": "obs/micro_cell"}

    def __init__(self, diameter_edges_um: list[float], aspect_edges: list[float] | None = None):
        self.diameter_edges = jnp.asarray(np.asarray(diameter_edges_um, dtype=np.float64))
        a_edges = [1e-6, 1e6] if aspect_edges is None else aspect_edges
        self.aspect_edges = jnp.asarray(np.asarray(a_edges, dtype=np.float64))
        if not np.all(np.diff(self.diameter_edges) > 0):
            raise ValueError("直径分格边界必须严格递增")
        if len(self.aspect_edges) != 2 or not (float(self.aspect_edges[0]) <= 1.0 < float(self.aspect_edges[1])):
            raise ValueError("宏观圆拟合观测模型要求单一长宽比分格且覆盖 aspect_ratio = 1")

    @property
    def n_cells(self) -> int:
        return len(self.diameter_edges) - 1

    def rhs(self, state: State, params: Params) -> State:
        return {}

    def timescale(self, state: State, params: Params):
        return jnp.inf

    def derived(self, state: State, params: Params) -> State:
        prob, count, mean_d = de_novo_microscopy_expectation(
            state["ves/membrane_lipid"],
            state["ves/conc"],
            params,
            self.diameter_edges,
        )
        return {
            "obs/micro_prob": prob,
            "obs/micro_count": count,
            "obs/micro_mean_diameter_um": mean_d,
        }
