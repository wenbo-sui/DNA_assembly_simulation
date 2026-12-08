"""分档网格约定：面积在对数坐标上均匀分档，每减半一次对应 m 档。网格整体随生长平移。

pop/area      参考网格面积 A_i⁰（µm²），A_{i+1}⁰ = A_i⁰ · 2^{1/m}，不随时间变化
pop/log_shift 网格在 ln A 上的整体平移 s(t)；当前面积 A_i = A_i⁰ · e^{s}
pop/n      各档囊泡数密度（1/m³ 悬液）
pop/volume 各档囊泡总体积（µm³ / m³ 悬液），平均体积 = volume / n
pop/solute 各档内腔溶质总量（amol / m³ 悬液）

存“总量”而不是“平均值”，这样分裂与平移都是守恒的线性转移（设计方案：状态树只存守恒量）。
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from core.units import WiringError

POP_UNITS = {
    "pop/area": "um**2",
    "pop/log_shift": "dimensionless",
    "pop/n": "1/m**3",
    "pop/volume": "um**3/m**3",
    "pop/solute": "amol/m**3",
}


def current_area(state) -> Array:
    return state["pop/area"] * jnp.exp(state["pop/log_shift"])[..., None]


def check_log_uniform(area, bins_per_halving: int | None = None) -> None:
    a = np.asarray(area)
    if a.ndim != 1 or a.size < 3:
        raise WiringError("pop/area 必须是至少 3 档的一维数组")
    dx = np.diff(np.log(a))
    if not np.allclose(dx, dx[0], rtol=1e-9, atol=0):
        raise WiringError("pop/area 必须在对数坐标上均匀分档")
    if bins_per_halving is not None and not np.isclose(dx[0] * bins_per_halving, np.log(2.0), rtol=1e-9):
        raise WiringError(
            f"网格间距 {dx[0]:.6g} 与 bins_per_halving={bins_per_halving} 不符（应为 ln2/m）"
        )


def safe_ratio(num: Array, den: Array, fallback) -> Array:
    """den > 0 时返回 num/den，否则返回 fallback；梯度在两侧都有限。"""
    pos = den > 0
    return jnp.where(pos, num / jnp.where(pos, den, 1.0), fallback)
