"""膜与囊泡的物理：纯 JAX 函数，不依赖任何框架（设计方案原则 4）。

内部单位：时间 s，面积 µm²，体积 µm³，浓度 mM（= mol/m³），
囊泡内溶质 amol（于是 amol/µm³ = mM），囊泡数密度 1/m³。
第一阶段为平均场：一个代表性囊泡 + 数密度，群体分布在后续插件中加入。
"""

from __future__ import annotations

import jax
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


def solute_permeation_rate(
    volume: Array,
    area: Array,
    solute: Array,
    p_s: Array,
    c_out: Array,
    chi_bend: Array = jnp.float64(1.0),
) -> Array:
    """弱透膜缓冲溶质的跨膜弛豫与膜弯曲能驱动的体积膨胀：
        dS/dt = P_s · A · [(c_out − S / V) + χ_bend · c_out · (1 − ν)]。

    依据：Sacerdote & Szostak, PNAS 102, 6004–6008 (2005), doi:10.1073/pnas.0408440102；
    Zhu & Szostak, J. Am. Chem. Soc. 131, 5705–5713 (2009), doi:10.1021/ja900919c
    （扁平/丝状油酸囊泡在弱透膜缓冲液中因弯曲弹性能弛豫缓慢吸入缓冲溶质与水，恢复球形 ν → 1）。
    P_s = 0 时严格退化为不透膜溶质守恒；ν = 1 且 c_in = c_out 时精确平衡（dS/dt = 0）。
    """
    c_in = solute / volume
    nu = jnp.clip(reduced_volume(area, volume), 0.0, 1.0)
    return p_s * area * ((c_out - c_in) + chi_bend * c_out * (1.0 - nu))


def de_novo_vesiculation_rates(
    micelle_lipid: Array,
    bilayer_lipid: Array,
    ves_lipid: Array,
    cac: Array,
    k_nuc_v: Array,
    n_nuc_v: Array,
    k_mat: Array,
    k_close: Array,
    k_inc: Array,
    a_lipid: Array,
    d0_ves: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    """碱性油酸胶束投加至缓冲液后的自发（de novo）成囊、基质效应催化与膜生长 ODE。

    文献依据：
    1. Blöchliger, Blocher, Walde & Luisi, J. Phys. Chem. B 102, 10383–10390 (1998),
       doi:10.1021/jp981234w（pH 跃迁下无种子自发成囊的诱导滞后期与种子消除滞后期现象）。
    2. Rasi, Mavelli & Luisi, J. Phys. Chem. B 107, 14068–14076 (2003),
       doi:10.1021/jp0277199；Mavelli & Luisi, J. Phys. Chem. 100, 16600–16607 (1996),
       doi:10.1021/jp960924c（非协同自发成核 + 既有双层膜基质自催化成囊速率方程）。
    3. Chen & Szostak, Biophys. J. 87, 988–998 (2004), doi:10.1529/biophysj.104.039875
       （超过临界聚集浓度 CAC 的胶束并入既有囊泡膜使面积正比于 A 增长）。

    三态脂质质量守恒（均为 O(1) 量级的 mM = mol/m³，避免初值为 0 时隐式求解器跨 20 个量级失稳）：
        M:     胶束态油酸浓度 (env/micelle_lipid, mM)
        B:     开放双层片中间体脂质浓度 (env/bilayer_lipid, mM)
        L_ves: 已闭合囊泡膜脂浓度 (ves/membrane_lipid, mM)
        dM/dt + dB/dt + dL_ves/dt = 0 恒成立。

    返回 (d_micelle_mM, d_bilayer_mM, d_ves_lipid_mM, j_close_pM, v0_each_um3)：
        j_close_pM: 单位时间新闭合诞生的囊泡摩尔浓度速率 (pM/s = 10⁻⁹ mol/(m³·s))
        v0_each_um3: 直径 d0_ves 的新生球形囊泡单囊泡体积 (µm³)
    """
    m_eff = jax.nn.softplus((micelle_lipid - cac) / 1e-4) * 1e-4
    b_pos = jnp.clip(bilayer_lipid, 0.0, None)
    l_pos = jnp.clip(ves_lipid, 0.0, None)

    # 胶束 → 开放双层片：按临界聚集浓度过饱和度 σ = (M − CAC)/CAC 标度的自发成核 + 基质自催化
    supersat = m_eff / cac
    r_nuc = k_nuc_v * cac * jnp.power(supersat + 1e-12, n_nuc_v) - k_nuc_v * cac * jnp.power(1e-12, n_nuc_v)
    r_mat = k_mat * m_eff * l_pos
    r_form = jnp.clip(r_nuc, 0.0, None) + r_mat

    # 开放双层片 → 闭合球形囊泡（直径 d0_ves，每个新生囊泡含 A0 / a_lipid 个脂质分子）
    r_close = k_close * b_pos  # mM/s
    a0_each = jnp.pi * d0_ves**2  # µm²
    v0_each = (jnp.pi / 6.0) * d0_ves**3  # µm³
    lipids_per_vesicle = a0_each / a_lipid  # 无量纲分子数
    j_close_pM = 1e9 * r_close / lipids_per_vesicle  # pM/s (= 10⁻⁹ mM/s)

    # 既有闭合囊泡吸收胶束生长：dA_i/dt = k_inc · M_eff · A_i
    r_grow = k_inc * m_eff * l_pos  # mM/s

    d_micelle = -(r_form + r_grow)
    d_bilayer = r_form - r_close
    d_ves_lipid = r_close + r_grow
    return d_micelle, d_bilayer, d_ves_lipid, j_close_pM, v0_each
