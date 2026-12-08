"""膜与囊泡的物理：纯 JAX 函数，不依赖任何框架（设计方案原则 4）。

内部单位：时间 s，面积 µm²，体积 µm³，浓度 mM（= mol/m³），
囊泡内溶质 amol（于是 amol/µm³ = mM），囊泡数密度 1/m³。
第一阶段为平均场：一个代表性囊泡 + 数密度，群体分布在后续插件中加入。
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

N_A = 6.02214076e23  # 1/mol


def incorporation_rates(
    micelle_lipid: Array, area: Array, k_inc: Array, a_lipid: Array, n_vesicles: Array
) -> tuple[Array, Array]:
    """胶束脂质并入膜。

    dA/dt = k_inc · M · A           （并入速率正比于游离胶束浓度与膜面积）
    dM/dt = -n_v · (dA/dt / a_lipid) / N_A

    a_lipid 是每并入一个分子使双层膜增加的面积（约为单叶头基面积的一半）。
    守恒量：M + n_v · A / (a_lipid · N_A)。
    """
    d_area = k_inc * micelle_lipid * area
    d_micelle = -n_vesicles * d_area / a_lipid / N_A
    return d_micelle, d_area


def osmotic_volume_rate(
    volume: Array, area: Array, solute: Array, p_f: Array, v_w: Array, c_out: Array
) -> Array:
    """渗透引起的体积变化：dV/dt = P_f · A · v_w · (c_in − c_out)，c_in = 溶质 / V。

    P_f 为膜的渗透水通透系数（µm/s），v_w 为水的偏摩尔体积（m³/mol）。
    平衡体积 V_eq = 溶质 / c_out。
    """
    c_in = solute / volume
    return p_f * area * v_w * (c_in - c_out)


def reduced_volume(area: Array, volume: Array) -> Array:
    """约化体积 ν = 6√π V / A^{3/2}；球形为 1，越小越偏离球形。"""
    return 6.0 * jnp.sqrt(jnp.pi) * volume / area**1.5


def equivalent_radius(area: Array) -> Array:
    """与膜面积相同的球的半径（µm）。"""
    return jnp.sqrt(area / (4.0 * jnp.pi))
