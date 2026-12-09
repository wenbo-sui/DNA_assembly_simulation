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


def fission_cap(asymmetry: Array, leak: Array) -> Array:
    """可分裂的 ν 上限：较小子囊泡 ν_d = (1 − ε)·ν / √φ 不能超过 1（球形）。对称、无泄漏时为 1/√2。"""
    return jnp.sqrt(asymmetry) / (1.0 - leak)


def fission_rate(nu: Array, f_max: Array, nu_c: Array, width: Array, cap=NU_FISSION_MAX) -> Array:
    """分裂速率：ν 低于 ν_c 时趋近 f_max 的平滑判据，乘以几何约束因子。

    几何约束因子在 ν ≤ cap − δ 时为 1，在 ν ≥ cap 时为 0，中间线性过渡（连续）。
    """
    geometric = jnp.clip((cap - nu) / NU_CAP_RAMP, 0.0, 1.0)
    return f_max * jax.nn.sigmoid((nu_c - nu) / width) * geometric


def binary_fission(
    n: Array, volume: Array, solute: Array, area: Array,
    f_max: Array, nu_c: Array, width: Array, m: int,
    asymmetry: Array = 0.5, leak: Array = 0.0,
) -> tuple[Array, Array, Array]:
    """二分裂：面积为 A 的母囊泡 → 面积 φA 与 (1 − φ)A 的两个子囊泡（φ ≤ 1/2）。

    - 对称（φ = 1/2）时两个子囊泡恰好落在第 i − m 档。
    - 不对称时目标面积一般落在两档之间，按“杠杆规则”分到相邻两档，使数目和面积严格守恒。
    - 体积和溶质按面积比例分给子囊泡；泄漏 ε 使子囊泡失去 ε 比例的溶质，
      体积随渗透平衡同比例减小（水与溶质一起离开）。
    - 较小子囊泡落到网格以下的档不分裂。

    数目 +1，总面积守恒；总体积与总溶质乘以 (1 − ε)。
    """
    nu = bin_reduced_volume(n, volume, area)
    r = fission_rate(nu, f_max, nu_c, width, fission_cap(asymmetry, leak))

    size = n.shape[-1]
    idx = jnp.arange(size, dtype=jnp.float64)
    step = 2.0 ** (1.0 / m)  # 相邻两档的面积比
    small_target = idx + m * jnp.log2(asymmetry)
    r = jnp.where(jnp.floor(small_target) >= 0, r, 0.0)

    loss_n, loss_v, loss_s = r * n, r * volume, r * solute
    dn, dv, ds = -loss_n, -loss_v, -loss_s
    for frac in (asymmetry, 1.0 - asymmetry):
        x = idx + m * jnp.log2(frac)  # 子囊泡目标位置（以档为单位，非整数）
        j = jnp.floor(x)
        w = (step ** (x - j) - 1.0) / (step - 1.0)  # 放到上一档的比例：使期望面积 = frac·A
        lo = jnp.clip(j, 0, size - 1).astype(jnp.int32)
        hi = jnp.clip(j + 1, 0, size - 1).astype(jnp.int32)
        keep = (1.0 - leak) * frac
        for d, val in ((0, loss_n), (1, keep * loss_v), (2, keep * loss_s)):
            target = (dn, dv, ds)[d].at[lo].add((1.0 - w) * val).at[hi].add(w * val)
            if d == 0:
                dn = target
            elif d == 1:
                dv = target
            else:
                ds = target
    return dn, dv, ds
