"""分档群体平衡的物理：纯 JAX 函数。

近似：同一档内的囊泡共享平均体积与平均溶质（矩封闭）。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from plugins.membrane.physics import N_A, reduced_volume
from plugins.population.grid import safe_ratio

#: 对称二分裂的几何上限：子囊泡 ν = √2·ν_母 不能超过 1（球形）
NU_FISSION_MAX = 2.0**-0.5
#: 在上限下方用宽度为此值的线性斜坡把速率连续地降到 0。
#: 不能用硬截断：接收子囊泡的档会在上限附近来回切换，求解器步长被逼到零。
NU_CAP_RAMP = 0.02


def sectional_growth(
    n: Array, area: Array, micelle_lipid: Array, k_inc: Array, a_lipid: Array
) -> tuple[Array, Array]:
    """胶束并入：每个囊泡 dA/dt = k·M·A，即 d(ln A)/dt = k·M 对所有囊泡相同。

    因此整个分布在 ln A 上刚性平移，用移动网格精确表示：只需 d(log_shift)/dt = kM，
    各档的数目、体积、溶质都不变，没有数值扩散，也不会从网格上端溢出。
    （若以后的生长定律不再正比于 A，就需要换成欧拉型有限体积格式。）

    返回 (d log_shift, d micelle_lipid)。脂质严格守恒。
    """
    d_shift = k_inc * micelle_lipid
    d_micelle = -d_shift * jnp.sum(n * area) / a_lipid / N_A
    return d_shift, d_micelle


def sectional_osmotic(
    n: Array, volume: Array, solute: Array, area: Array,
    p_f: Array, v_w: Array, c_out: Array,
) -> Array:
    """各档总体积的渗透变化：d(总体积)/dt = n · P_f · A · v_w · (c_in − c_out)。"""
    c_in = safe_ratio(solute, volume, c_out)  # amol/µm³ = mM；空档不流动
    return n * p_f * area * v_w * (c_in - c_out)


def bin_reduced_volume(n: Array, volume: Array, area: Array) -> Array:
    return reduced_volume(area, safe_ratio(volume, n, 0.0))


def fission_rate(nu: Array, f_max: Array, nu_c: Array, width: Array) -> Array:
    """分裂速率：ν 低于 ν_c 时趋近 f_max 的平滑判据，乘以几何约束因子。

    几何约束因子在 ν ≤ 1/√2 − δ 时为 1，在 ν ≥ 1/√2 时为 0，中间线性过渡（连续）。
    """
    geometric = jnp.clip((NU_FISSION_MAX - nu) / NU_CAP_RAMP, 0.0, 1.0)
    return f_max * jax.nn.sigmoid((nu_c - nu) / width) * geometric


def binary_fission(
    n: Array, volume: Array, solute: Array, area: Array,
    f_max: Array, nu_c: Array, width: Array, m: int,
) -> tuple[Array, Array, Array]:
    """对称二分裂：第 i 档的母囊泡 → 两个子囊泡落到第 i−m 档（面积减半）。

    数目 +1，总面积、总体积、总溶质守恒；子囊泡 ν = √2 · ν_母。
    前 m 档没有可落的档位，不分裂。
    """
    r = fission_rate(bin_reduced_volume(n, volume, area), f_max, nu_c, width)
    r = r.at[:m].set(0.0)

    def transfer(q: Array, multiplicity: float) -> Array:
        loss = r * q
        return (-loss).at[:-m].add(multiplicity * loss[m:])

    return transfer(n, 2.0), transfer(volume, 1.0), transfer(solute, 1.0)
