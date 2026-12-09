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
from plugins.population.grid import POP_UNITS, current_area, safe_ratio
from plugins.population.physics import bin_reduced_volume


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
