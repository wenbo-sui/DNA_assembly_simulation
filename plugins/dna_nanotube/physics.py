"""DNA 纳米管组装与囊泡捕获的物理函数：纯 JAX，不依赖编排框架（设计方案原则 4）。

文献依据：
1. Rothemund, Ekani-Nkodo, Papadakis, Kumar, Fygenson & Winfree, J. Am. Chem. Soc. 126,
   16344–16352 (2004), doi:10.1021/ja044319l（DAE-E tile 几何参数：轴向步长 14.3 nm，
   平均周长 7 tiles，持久长度 ~4 µm）。
2. Mardanlou, Yaghoubi, Green, Subramanian, Hariadi, Kim & Franco, Natural Computing 17,
   183–199 (2018), doi:10.1007/s11047-017-9641-0（DNA 纳米管粗粒化四过程动力学：成核、
   可逆延伸、端对端连接、断裂；实验标定 k_elong ≈ 3.47×10⁶ M⁻¹s⁻¹，K_d ≈ 0.11 µM）。
3. Pacella, Mardanlou, Agarwal, Patel, Jelezniakov, Mohammed, Franco & Schulman,
   Mol. Syst. Des. Eng. 5, 559–570 (2020), doi:10.1039/C9ME00068B（与长度无关的常数端对端连接率）。
4. Mohammed & Schulman, Nano Lett. 13, 4006–4013 (2013), doi:10.1021/nl400881w；
   Schulman & Winfree, PNAS 104, 15236–15241 (2007), doi:10.1073/pnas.0701467104（成核势垒与可逆生长）。
5. Giddings, Kucera, Russell & Myers, J. Phys. Chem. 72, 4397–4408 (1968),
   doi:10.1021/j100859a008（刚性细杆在球形腔内的精确空间-取向排斥分配系数）。

内部单位：时间 s，长度 µm，体积 µm³，浓度 mM（= mol/m³）。
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from plugins.membrane.physics import N_A

#: 1 mM (= 1 mol/m³) 在 1 µm³ (= 10⁻¹⁸ m³) 体积中对应的分子数：10⁻¹⁸ · N_A ≈ 6.02214×10⁵
OMEGA_MM_PER_UM3 = 1e-18 * N_A


def tiles_to_length_um(n_tiles: Array, tile_length_um: Array, tiles_per_ring: Array) -> Array:
    """由纳米管所含离散 tile 数换算轴向长度（µm）：L = m · δl / N_circ（Rothemund et al. 2004）。"""
    return n_tiles * tile_length_um / tiles_per_ring


def rigid_rod_capture_factor(length_um: Array, diameter_um: Array) -> Array:
    """刚性纳米管（L_p ≈ 4 µm）在直径为 d 的闭合球形囊泡内的平衡空间-取向排斥分配系数 K_rod(L, d)。

    精确几何推导（Giddings et al., J. Phys. Chem. 72, 4397, 1968）：
    球体为凸集，长为 L 的刚性细杆完全位于半径 R = d/2 的球腔内当且仅当两端点均在球内，
    允许的质心体积为相距 L 的两等半径球交集体积与球体积之比：
        K_rod(L, d) = 1 − (3/2)(L/d) + (1/2)(L/d)³   (0 ≤ L < d)
        K_rod(L, d) = 0                               (L ≥ d)
    对所有取向求平均后仍精确等于该闭式多项式，无经验拟合参数。
    """
    x = jnp.where(diameter_um > 0.0, jnp.clip(length_um, 0.0, None) / jnp.maximum(diameter_um, 1e-30), 1.0)
    poly = 1.0 - 1.5 * x + 0.5 * x**3
    return jnp.where(x < 1.0, jnp.clip(poly, 0.0, 1.0), 0.0)


def nanotube_moment_rates(
    monomer: Array,
    tube_conc: Array,
    polymer_tile: Array,
    k_nuc: Array,
    n_nuc: Array,
    k_elong: Array,
    c_crit: Array,
    k_join: Array,
) -> tuple[Array, Array, Array]:
    """体相 DNA 纳米管群体矩方程（Mardanlou et al. 2018 + Pacella et al. 2020 的热力学极限）。

    状态（单位均为 mM = mol/m³）：
        monomer:      游离 DNA tile 单体浓度 c_1
        tube_conc:    纳米管摩尔数浓度 c_T
        polymer_tile: 已组装入纳米管的 tile 总浓度 c_P

    精确守恒量：c_1 + c_P = 总 DNA tile 浓度（恒定）。

    亚临界解聚矩封闭：设管长超过临界核 n_nuc 的平均余量 µ_e = max(c_P − n_nuc·c_T, 0) / c_T，
    在平移几何分布最大熵封闭下，处于临界核大小 (m = n_nuc) 的管占比 p_nuc = 1 / (1 + µ_e)。
    解离事件发生在 m > n_nuc 的管上释放 1 个单体；发生在 m = n_nuc 的管上使核解体释放 n_nuc 个单体并使管数 −1。
    """
    c1 = jnp.clip(monomer, 0.0, None)
    ct = jnp.clip(tube_conc, 0.0, None)
    cp = jnp.clip(polymer_tile, 0.0, None)

    # 1. 初级成核：R_nuc = k_nuc · c_1 · (c_1 / c_crit)^{n_nuc − 1}
    r_nuc = k_nuc * c1 * jnp.power(c1 / c_crit + 1e-15, n_nuc - 1.0)

    # 2. 可逆延伸与临界核解体：k_off = k_elong · c_crit（细致平衡）
    r_add = k_elong * c1 * ct
    k_off = k_elong * c_crit
    excess = jnp.clip(cp - n_nuc * ct, 0.0, None)
    ct_reg = ct + 1e-15 * c_crit
    mean_excess = excess / ct_reg
    p_at_nucleus = 1.0 / (1.0 + mean_excess)

    r_det_shrink = k_off * ct * (1.0 - p_at_nucleus)  # m > n_nuc：仅释放 1 个 tile
    r_det_dissolve = k_off * ct * p_at_nucleus  # m = n_nuc：整核解体

    # 3. 端对端连接（Pacella, Franco & Schulman 2020 常数连接率模型）：两管合一，polymer_tile 不变
    r_join = k_join * ct**2

    d_tube = r_nuc - r_det_dissolve - r_join
    d_poly = n_nuc * r_nuc + r_add - r_det_shrink - n_nuc * r_det_dissolve
    d_monomer = -d_poly
    return d_monomer, d_tube, d_poly
