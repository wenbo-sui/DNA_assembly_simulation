"""膜插件的 Process 包装：只声明端口、单位和参数，物理在 physics.py。"""

from __future__ import annotations

import jax.numpy as jnp

from plugins.membrane import physics
from core.process import Params, State


class MicelleIncorporation:
    name = "membrane.micelle_incorporation"
    parameters = {"k_inc": "1/(mM*s)", "a_lipid": "um**2", "n_vesicles": "1/m**3"}
    inputs = {"env/micelle_lipid": "mM", "ves/area": "um**2"}
    outputs = {"env/micelle_lipid": "mM", "ves/area": "um**2"}
    differentiable = True

    def rhs(self, state: State, params: Params) -> State:
        d_m, d_a = physics.incorporation_rates(
            state["env/micelle_lipid"],
            state["ves/area"],
            params["k_inc"],
            params["a_lipid"],
            params["n_vesicles"],
        )
        return {"env/micelle_lipid": d_m, "ves/area": d_a}

    def timescale(self, state: State, params: Params):
        return 1.0 / (params["k_inc"] * state["env/micelle_lipid"])


class OsmoticVolume:
    name = "membrane.osmotic_volume"
    parameters = {"P_f": "um/s", "v_w": "m**3/mol", "c_out": "mM"}
    inputs = {"ves/volume": "um**3", "ves/area": "um**2", "ves/solute": "amol"}
    outputs = {"ves/volume": "um**3"}
    derived_units = {"ves/nu": "dimensionless", "ves/radius": "um"}
    differentiable = True

    def rhs(self, state: State, params: Params) -> State:
        d_v = physics.osmotic_volume_rate(
            state["ves/volume"],
            state["ves/area"],
            state["ves/solute"],
            params["P_f"],
            params["v_w"],
            params["c_out"],
        )
        return {"ves/volume": d_v}

    def timescale(self, state: State, params: Params):
        return state["ves/volume"] / (
            params["P_f"] * state["ves/area"] * params["v_w"] * params["c_out"]
        )

    def derived(self, state: State, params: Params) -> State:
        return {
            "ves/nu": physics.reduced_volume(state["ves/area"], state["ves/volume"]),
            "ves/radius": physics.equivalent_radius(state["ves/area"]),
        }


# ---- 分档群体版本：同样的膜物理，作用在 plugins.population 的分档状态上 ----

from plugins.population import physics as pop_physics  # noqa: E402
from plugins.population.grid import POP_UNITS, check_log_uniform, current_area, safe_ratio  # noqa: E402


class SectionalMicelleIncorporation:
    """胶束并入（群体版）：网格整体平移，数目/体积/溶质不变。"""

    name = "membrane.sectional_incorporation"
    parameters = {"k_inc": "1/(mM*s)", "a_lipid": "um**2"}
    inputs = {**POP_UNITS, "env/micelle_lipid": "mM"}
    outputs = {"pop/log_shift": "dimensionless", "env/micelle_lipid": "mM"}
    differentiable = True

    def validate(self, state: State, params: Params) -> None:
        check_log_uniform(state["pop/area"])

    def rhs(self, state: State, params: Params) -> State:
        d_shift, d_m = pop_physics.sectional_growth(
            state["pop/n"], current_area(state), state["env/micelle_lipid"],
            params["k_inc"], params["a_lipid"],
        )
        return {"pop/log_shift": d_shift, "env/micelle_lipid": d_m}

    def timescale(self, state: State, params: Params):
        return 1.0 / (params["k_inc"] * state["env/micelle_lipid"])


class SectionalOsmoticVolume:
    name = "membrane.sectional_osmotic"
    parameters = {"P_f": "um/s", "v_w": "m**3/mol", "c_out": "mM"}
    inputs = dict(POP_UNITS)
    outputs = {"pop/volume": POP_UNITS["pop/volume"]}
    differentiable = True

    def rhs(self, state: State, params: Params) -> State:
        dv = pop_physics.sectional_osmotic(
            state["pop/n"], state["pop/volume"], state["pop/solute"], current_area(state),
            params["P_f"], params["v_w"], params["c_out"],
        )
        return {"pop/volume": dv}

    def timescale(self, state: State, params: Params):
        n = state["pop/n"].sum()
        v = safe_ratio(state["pop/volume"].sum(), n, 0.0)
        a = safe_ratio((state["pop/n"] * current_area(state)).sum(), n, 0.0)
        return v / (params["P_f"] * a * params["v_w"] * params["c_out"])


class DeNovoVesiculation:
    """油酸胶束 pH 跃迁自发成囊、基质自催化闭合、膜生长与 Smoluchowski 囊泡等渗融合（群体矩 ODE）。

    状态采用 O(1)–O(100) 自然摩尔/体积分数量纲（mM, pM, mL/L, uM）；跨膜水与溶质通量严格采用纯
    Kedem–Katchalsky 与纯 Fick 定律（无任何自造弯曲项），高盐（如 TANa）下的粒径/体积增长由
    Smoluchowski 双分子囊泡融合驱动。
    文献依据：Blöchliger et al. (1998) JPCB 102, 10383；Rasi, Mavelli & Luisi (2003) JPCB 107, 14068；
    Chen & Szostak (2004) Biophys. J. 87, 988；Nir, Bentz & Wilschut (1980) Biochemistry 19, 6030；
    Cheng & Luisi (2003) JPCB 107, 10940；Sacerdote & Szostak (2005) PNAS 102, 6004。
    """

    name = "membrane.de_novo_vesiculation"
    parameters = {
        "cac": "mM",
        "k_nuc_v": "1/s",
        "n_nuc_v": "dimensionless",
        "k_mat": "1/(mM*s)",
        "k_close": "1/s",
        "k_inc": "1/(mM*s)",
        "k_fuse": "1/(pM*s)",
        "a_lipid": "um**2",
        "d0_ves": "um",
        "P_f": "um/s",
        "P_s": "um/s",
        "v_w": "m**3/mol",
        "c_out": "mM",
    }
    inputs = {
        "env/micelle_lipid": "mM",
        "env/bilayer_lipid": "mM",
        "ves/membrane_lipid": "mM",
        "ves/conc": "pM",
        "ves/volume_frac": "mL/L",
        "ves/solute_total": "uM",
    }
    outputs = dict(inputs)
    derived_units = {
        "ves/number": "1/m**3",
        "ves/closure_flux": "1/(m**3*s)",
        "ves/mean_area": "um**2",
        "ves/mean_volume": "um**3",
        "ves/mean_nu": "dimensionless",
    }
    differentiable = True

    def rhs(self, state: State, params: Params) -> State:
        d_m, d_b, d_l, j_close_pM, d_ves_conc, v0_each = physics.de_novo_vesiculation_rates(
            state["env/micelle_lipid"],
            state["env/bilayer_lipid"],
            state["ves/membrane_lipid"],
            state["ves/conc"],
            params["cac"],
            params["k_nuc_v"],
            params["n_nuc_v"],
            params["k_mat"],
            params["k_close"],
            params["k_inc"],
            params["k_fuse"],
            params["a_lipid"],
            params["d0_ves"],
        )
        # 换算关系：1 pM 囊泡 = 10⁻⁹ mol/m³ = (10⁻⁹ N_A) 个/m³；1 mL/L = 10¹⁵ µm³/m³；1 uM = 1 mL/L · 1 mM
        n_per_m3_from_pM = 1e-9 * physics.N_A
        vol_from_close = (j_close_pM * n_per_m3_from_pM * v0_each) / 1e15  # (mL/L)/s

        l_pos = jnp.clip(state["ves/membrane_lipid"], 0.0, None)
        vol_pos = jnp.clip(state["ves/volume_frac"], 0.0, None)
        sol_pos = jnp.clip(state["ves/solute_total"], 0.0, None)

        # 平滑正则化消除 t=0 (全零囊泡) 处的 0/0 雅可比跳变
        v_reg = 1e-9
        c_in = (sol_pos + params["c_out"] * v_reg) / (vol_pos + v_reg)  # mM
        total_area_per_m3 = l_pos * params["a_lipid"] * physics.N_A  # µm²/m³

        # 100% 纯 Kedem–Katchalsky 渗透水通量 + 100% 纯 Fick 溶质扩散（零经验弯曲项）
        d_v_osm = (params["P_f"] * total_area_per_m3 * params["v_w"] * (c_in - params["c_out"])) / 1e15
        d_s_perm = (params["P_s"] * total_area_per_m3 * (params["c_out"] - c_in)) / 1e15

        return {
            "env/micelle_lipid": d_m,
            "env/bilayer_lipid": d_b,
            "ves/membrane_lipid": d_l,
            "ves/conc": d_ves_conc,
            "ves/volume_frac": vol_from_close + d_v_osm,
            "ves/solute_total": vol_from_close * params["c_out"] + d_s_perm,
        }

    def timescale(self, state: State, params: Params):
        m_eff = safe_ratio(state["env/micelle_lipid"], 1.0, 1.0)
        c_ves = jnp.clip(state["ves/conc"], 0.0, None)
        rate = (
            params["k_close"]
            + (params["k_mat"] + params["k_inc"]) * m_eff
            + params["k_nuc_v"]
            + params["k_fuse"] * c_ves
        )
        return 1.0 / rate

    def derived(self, state: State, params: Params) -> State:
        n_per_m3 = state["ves/conc"] * 1e-9 * physics.N_A
        total_area = state["ves/membrane_lipid"] * params["a_lipid"] * physics.N_A
        total_vol = state["ves/volume_frac"] * 1e15
        mean_a = safe_ratio(total_area, n_per_m3, 0.0)
        mean_v = safe_ratio(total_vol, n_per_m3, 0.0)
        _, _, _, j_close_pM, _, _ = physics.de_novo_vesiculation_rates(
            state["env/micelle_lipid"],
            state["env/bilayer_lipid"],
            state["ves/membrane_lipid"],
            state["ves/conc"],
            params["cac"],
            params["k_nuc_v"],
            params["n_nuc_v"],
            params["k_mat"],
            params["k_close"],
            params["k_inc"],
            params["k_fuse"],
            params["a_lipid"],
            params["d0_ves"],
        )
        return {
            "ves/number": n_per_m3,
            "ves/closure_flux": j_close_pM * 1e-9 * physics.N_A,
            "ves/mean_area": mean_a,
            "ves/mean_volume": mean_v,
            "ves/mean_nu": safe_ratio(
                6.0 * jnp.sqrt(jnp.pi) * mean_v,
                jnp.maximum(mean_a, 1e-30) ** 1.5,
                1.0,
            ),
        }


class MinimalDeNovoVesiculation:
    """精简 3 变量油酸自发成囊、膜生长与等渗碰撞融合 ODE（默认模型，与完整版 DeNovoVesiculation 并存）。

    仅追踪 3 个宏观状态（env/micelle_lipid, ves/membrane_lipid, ves/conc），省去开放双层片中间态
    与等渗 TANa 下恒为零的跨膜水/溶质渗透方程。
    文献依据：Rasi, Mavelli & Luisi (2003) JPCB 107, 14068；Blöchliger et al. (1998) JPCB 102, 10383；
    Chen & Szostak (2004) Biophys. J. 87, 988；Nir, Bentz & Wilschut (1980) Biochemistry 19, 6030；
    Cheng & Luisi (2003) JPCB 107, 10940。
    """

    name = "membrane.minimal_de_novo_vesiculation"
    parameters = {
        "cac": "mM",
        "k_nuc_v": "1/s",
        "n_nuc_v": "dimensionless",
        "k_mat": "1/(mM*s)",
        "k_inc": "1/(mM*s)",
        "k_fuse": "1/(pM*s)",
        "a_lipid": "um**2",
        "d0_ves": "um",
    }
    inputs = {
        "env/micelle_lipid": "mM",
        "ves/membrane_lipid": "mM",
        "ves/conc": "pM",
    }
    outputs = dict(inputs)
    derived_units = {
        "ves/number": "1/m**3",
        "ves/closure_flux": "1/(m**3*s)",
        "ves/mean_area": "um**2",
        "ves/equiv_diameter": "um",
    }
    differentiable = True

    def rhs(self, state: State, params: Params) -> State:
        d_m, d_l, _, d_ves_conc, _ = physics.minimal_de_novo_vesiculation_rates(
            state["env/micelle_lipid"],
            state["ves/membrane_lipid"],
            state["ves/conc"],
            params["cac"],
            params["k_nuc_v"],
            params["n_nuc_v"],
            params["k_mat"],
            params["k_inc"],
            params["k_fuse"],
            params["a_lipid"],
            params["d0_ves"],
        )
        return {
            "env/micelle_lipid": d_m,
            "ves/membrane_lipid": d_l,
            "ves/conc": d_ves_conc,
        }

    def timescale(self, state: State, params: Params):
        m_eff = safe_ratio(state["env/micelle_lipid"], 1.0, 1.0)
        c_ves = jnp.clip(state["ves/conc"], 0.0, None)
        rate = (params["k_mat"] + params["k_inc"]) * m_eff + params["k_nuc_v"] + params["k_fuse"] * c_ves
        return 1.0 / jnp.maximum(rate, 1e-12)

    def derived(self, state: State, params: Params) -> State:
        n_per_m3 = state["ves/conc"] * 1e-9 * physics.N_A
        total_area = state["ves/membrane_lipid"] * params["a_lipid"] * physics.N_A
        mean_a = safe_ratio(total_area, n_per_m3, 0.0)
        _, _, j_birth_pM, _, _ = physics.minimal_de_novo_vesiculation_rates(
            state["env/micelle_lipid"],
            state["ves/membrane_lipid"],
            state["ves/conc"],
            params["cac"],
            params["k_nuc_v"],
            params["n_nuc_v"],
            params["k_mat"],
            params["k_inc"],
            params["k_fuse"],
            params["a_lipid"],
            params["d0_ves"],
        )
        return {
            "ves/number": n_per_m3,
            "ves/closure_flux": j_birth_pM * 1e-9 * physics.N_A,
            "ves/mean_area": mean_a,
            "ves/equiv_diameter": jnp.sqrt(jnp.maximum(mean_a, 0.0) / jnp.pi),
        }


class SizeSelectiveAggregation:
    """可组合的大囊泡优先絮凝/沉降脱悬过程（与 MinimalDeNovoVesiculation 或 DeNovoVesiculation 增量耦合）。

    设计方案原则 1（组合优先）：不改动既有成囊过程与 core/，通过共享状态树增量耦合，
    并将脱悬脂质记入 env/aggregated_lipid 以严格保持全体系总脂质守恒。
    """

    name = "membrane.size_selective_aggregation"
    parameters = {
        "k_agg": "1/s",
        "a_lipid": "um**2",
        "d0_ves": "um",
        "sigma_ln_d": "dimensionless",
    }
    inputs = {
        "ves/membrane_lipid": "mM",
        "ves/conc": "pM",
        "env/aggregated_lipid": "mM",
    }
    outputs = dict(inputs)
    differentiable = True

    def rhs(self, state: State, params: Params) -> State:
        d_l, d_c, d_agg = physics.size_selective_aggregation_rates(
            state["ves/membrane_lipid"],
            state["ves/conc"],
            params["k_agg"],
            params["a_lipid"],
            params["d0_ves"],
            params["sigma_ln_d"],
        )
        return {
            "ves/membrane_lipid": d_l,
            "ves/conc": d_c,
            "env/aggregated_lipid": d_agg,
        }

    def timescale(self, state: State, params: Params):
        n_per_m3 = jnp.clip(state["ves/conc"], 0.0, None) * 1e-9 * physics.N_A
        total_area = jnp.clip(state["ves/membrane_lipid"], 0.0, None) * params["a_lipid"] * physics.N_A
        a0 = jnp.pi * params["d0_ves"] ** 2
        mean_a = safe_ratio(total_area, n_per_m3, a0)
        rate = params["k_agg"] * (mean_a / jnp.maximum(a0, 1e-12)) * jnp.exp(4.0 * params["sigma_ln_d"] ** 2)
        return 1.0 / jnp.maximum(rate, 1e-12)
