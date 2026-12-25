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
) -> Array:
    """可透膜溶质的纯 Fick 第一定律跨膜扩散速率：dS/dt = P_s · A · (c_out − S / V)。

    文献依据：Sacerdote & Szostak, PNAS 102, 6004–6008 (2005), doi:10.1073/pnas.0408440102；
    Mavelli & Ruiz-Mirazo, Phil. Trans. R. Soc. B 362, 1789–1802 (2007), doi:10.1098/rstb.2007.2071。
    不含任何人为弯曲经验附加项；等渗 (S / V = c_out) 或不透膜盐 (P_s = 0) 时通量严格为零。
    """
    c_in = solute / volume
    return p_s * area * (c_out - c_in)


def de_novo_vesiculation_rates(
    micelle_lipid: Array,
    bilayer_lipid: Array,
    ves_lipid: Array,
    ves_conc_pM: Array,
    cac: Array,
    k_nuc_v: Array,
    n_nuc_v: Array,
    k_mat: Array,
    k_close: Array,
    k_inc: Array,
    k_fuse: Array,
    a_lipid: Array,
    d0_ves: Array,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """碱性油酸胶束投加至 TANa 缓冲液后的自发成囊、基质催化、膜生长与 Smoluchowski 囊泡融合 ODE。

    文献依据：
    1. Blöchliger, Blocher, Walde & Luisi, J. Phys. Chem. B 102, 10383–10390 (1998),
       doi:10.1021/jp981234w；Rasi, Mavelli & Luisi, J. Phys. Chem. B 107, 14068–14076 (2003),
       doi:10.1021/jp0277199（过饱和自发成核 + 既有双层膜基质自催化成囊）。
    2. Chen & Szostak, Biophys. J. 87, 988–998 (2004), doi:10.1529/biophysj.104.039875
       （胶束并入既有囊泡膜使面积正比于 A 增长）。
    3. Nir, Bentz & Wilschut, Biochemistry 19, 6030–6036 (1980), doi:10.1021/bi00567a013；
       Cheng & Luisi, J. Phys. Chem. B 107, 10940–10945 (2003), doi:10.1021/jp034456p
       （高 Na⁺ 盐静电屏蔽下双分子 Smoluchowski 囊泡等渗碰撞融合：dC_ves/dt = J_close − k_fuse·C_ves²，
       融合严格保持总膜脂与总包封等渗腔液体积守恒，使单囊泡平均体积与粒径随时间增大）。

    返回 (d_micelle_mM, d_bilayer_mM, d_ves_lipid_mM, j_close_pM, d_ves_conc_pM, v0_each_um3)。
    """
    m_eff = jax.nn.softplus((micelle_lipid - cac) / 1e-4) * 1e-4
    b_pos = jnp.clip(bilayer_lipid, 0.0, None)
    l_pos = jnp.clip(ves_lipid, 0.0, None)
    c_ves_pos = jnp.clip(ves_conc_pM, 0.0, None)

    # 胶束 → 开放双层片：过饱和自发成核 + 基质自催化
    supersat = m_eff / cac
    r_nuc = k_nuc_v * cac * jnp.power(supersat + 1e-12, n_nuc_v) - k_nuc_v * cac * jnp.power(1e-12, n_nuc_v)
    r_mat = k_mat * m_eff * l_pos
    r_form = jnp.clip(r_nuc, 0.0, None) + r_mat

    # 开放双层片 → 闭合球形囊泡（直径 d0_ves）
    r_close = k_close * b_pos  # mM/s
    a0_each = jnp.pi * d0_ves**2  # µm²
    v0_each = (jnp.pi / 6.0) * d0_ves**3  # µm³
    lipids_per_vesicle = a0_each / a_lipid
    j_close_pM = 1e9 * r_close / lipids_per_vesicle  # pM/s (= 10⁻⁹ mM/s)

    # 既有闭合囊泡吸收胶束生长 + Smoluchowski 等渗双分子囊泡融合 (k_fuse 内部单位 1/(pM*s))
    r_grow = k_inc * m_eff * l_pos  # mM/s
    r_fuse_pM = k_fuse * (c_ves_pos**2)  # pM/s

    d_micelle = -(r_form + r_grow)
    d_bilayer = r_form - r_close
    d_ves_lipid = r_close + r_grow
    d_ves_conc = j_close_pM - r_fuse_pM
    return d_micelle, d_bilayer, d_ves_lipid, j_close_pM, d_ves_conc, v0_each


def minimal_de_novo_vesiculation_rates(
    micelle_lipid: Array,
    ves_lipid: Array,
    ves_conc_pM: Array,
    cac: Array,
    k_nuc_v: Array,
    n_nuc_v: Array,
    k_mat: Array,
    k_inc: Array,
    k_fuse: Array,
    a_lipid: Array,
    d0_ves: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    """精简 3 变量油酸自发成囊、膜生长与等渗囊泡融合 ODE（M, L_ves, C_ves）。

    去掉开放双层圆盘中间态 B(t) 与等渗条件下恒为零的跨膜水/溶质渗透项，保留 3 组核心文献公式：
    1. Rasi, Mavelli & Luisi, J. Phys. Chem. B 107, 14068–14076 (2003), doi:10.1021/jp0277199；
       Blöchliger, Blocher, Walde & Luisi, J. Phys. Chem. B 102, 10383–10390 (1998), doi:10.1021/jp981234w
       （过饱和自发成核 + 既有囊泡膜基质效应自催化直接生成闭合囊泡：r_form = r_nuc + k_mat·M_eff·L_ves）。
    2. Chen & Szostak, Biophys. J. 87, 988–998 (2004), doi:10.1529/biophysj.104.039875
       （既有囊泡吸收胶束扩膜生长：r_grow = k_inc·M_eff·L_ves）。
    3. Nir, Bentz & Wilschut, Biochemistry 19, 6030–6036 (1980), doi:10.1021/bi00567a013；
       Cheng & Luisi, J. Phys. Chem. B 107, 10940–10945 (2003), doi:10.1021/jp034456p
       （等渗碰撞融合伴随内腔水相体积合并：dC_ves/dt = J_birth − k_fuse·C_ves²；k_fuse=0 时退化为纯油酸常体积极限）。

    返回 (d_micelle_mM, d_ves_lipid_mM, j_birth_pM, d_ves_conc_pM, v0_each_um3)。
    """
    m_eff = jax.nn.softplus((micelle_lipid - cac) / 1e-4) * 1e-4
    l_pos = jnp.clip(ves_lipid, 0.0, None)
    c_ves_pos = jnp.clip(ves_conc_pM, 0.0, None)

    supersat = m_eff / cac
    r_nuc = k_nuc_v * cac * jnp.power(supersat + 1e-12, n_nuc_v) - k_nuc_v * cac * jnp.power(1e-12, n_nuc_v)
    r_mat = k_mat * m_eff * l_pos
    r_form = jnp.clip(r_nuc, 0.0, None) + r_mat

    a0_each = jnp.pi * d0_ves**2  # µm²
    v0_each = (jnp.pi / 6.0) * d0_ves**3  # µm³
    lipids_per_vesicle = a0_each / a_lipid
    j_birth_pM = 1e9 * r_form / lipids_per_vesicle  # pM/s

    r_grow = k_inc * m_eff * l_pos  # mM/s
    r_fuse_pM = k_fuse * (c_ves_pos**2)  # pM/s

    d_micelle = -(r_form + r_grow)
    d_ves_lipid = r_form + r_grow
    d_ves_conc = j_birth_pM - r_fuse_pM
    return d_micelle, d_ves_lipid, j_birth_pM, d_ves_conc, v0_each


def size_selective_aggregation_rates(
    ves_lipid: Array,
    ves_conc_pM: Array,
    k_agg: Array,
    a_lipid: Array,
    d0_ves: Array,
    sigma_ln_d: Array,
) -> tuple[Array, Array, Array]:
    """大粒径优先聚集/沉降脱悬损失：r_agg(D) = k_agg · (A / A0) = k_agg · (D / d0_ves)²。

    物理依据：高盐电解质（如 TANa）静电屏蔽下的 Stokes 重力沉降与表面积成正比的絮凝脱悬
    （Stokes 沉降速率 v_s ∝ D² ∝ A；Lee, Chen & Gieseke, Aerosol Sci. Technol. 3, 53–62, 1984；
    Pratsinis, J. Colloid Interface Sci. 124, 416–427, 1988 对数正态双矩封闭）。
    在保持总膜面积守恒的对数正态粒径分布 ln D ~ N(ln d_med, σ_ln_d²) 下：
        E[A] = Ā，E[A²] = Ā² · exp(4·σ_ln_d²)，
    因此单分散囊泡浓度与膜脂的精确矩汇项分别为：
        (dC_ves/dt)_agg = −k_agg · (Ā / A0) · C_ves
        (dL_ves/dt)_agg = −k_agg · (Ā / A0) · exp(4·σ_ln_d²) · L_ves
        (dL_agg/dt)_agg = −(dL_ves/dt)_agg
    总脂质 M + L_ves + L_agg 严格守恒；当 σ_ln_d > 0 时，大囊泡优先脱悬使在悬囊泡数与均面积同步回落。

    返回 (d_ves_lipid_mM, d_ves_conc_pM, d_agg_lipid_mM)。
    """
    l_pos = jnp.clip(ves_lipid, 0.0, None)
    c_pos = jnp.clip(ves_conc_pM, 0.0, None)

    n_total = c_pos * 1e-9 * N_A
    area_total = l_pos * a_lipid * N_A
    a0 = jnp.pi * d0_ves**2
    n_reg = 1e3  # 1/m³ 正则项，保证 t=0 全零状态处雅可比平滑有限且零状态严格不动
    mean_area = area_total / (n_total + n_reg)
    area_ratio = mean_area / jnp.maximum(a0, 1e-12)

    moment2_factor = jnp.exp(4.0 * (sigma_ln_d**2))
    loss_conc_pM = k_agg * area_ratio * c_pos
    loss_lipid_mM = k_agg * area_ratio * moment2_factor * l_pos
    return -loss_lipid_mM, -loss_conc_pM, loss_lipid_mM
