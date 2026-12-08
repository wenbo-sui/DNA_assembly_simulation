"""DLS 观测模型：按散射强度加权的粒径分布、Z-average 与 PDI（累积量分析）。

近似：流体力学直径取等面积球直径 2R；非球形（ν < 1）囊泡的真实扩散系数会略有不同。
"""

from __future__ import annotations

import jax.numpy as jnp

from core.process import Params, State
from observables import optics
from plugins.population.grid import POP_UNITS, current_area, safe_ratio


def dls_summary(n: jnp.ndarray, area_um2: jnp.ndarray, params: Params,
                wavelength_m: float, angle_rad: float) -> dict[str, jnp.ndarray]:
    """返回各档直径（nm）、归一化强度分布、Z-average（nm）和 PDI。

    强度权重 wᵢ = nᵢ · Aᵢ² · P(q Rᵢ)（散射物质量 ∝ A，常数前因子在归一化中消去）。
    扩散衰减率 Γ ∝ 1/D，累积量分析给出
        Z-average = Σw / Σ(w/D)，PDI = Var_w(1/D) / ⟨1/D⟩_w²。
    """
    area = area_um2 * 1e-12
    radius = jnp.sqrt(area / (4.0 * jnp.pi))
    diameter_nm = 2.0 * radius * 1e9
    k = optics.wavenumber(wavelength_m, params["ri_medium"])
    q = optics.scattering_vector(k, angle_rad)
    w = n * area**2 * optics.shell_form_factor(q, radius)

    w_sum = jnp.sum(w, axis=-1)
    g1 = jnp.sum(w / diameter_nm, axis=-1)  # ∝ ⟨Γ⟩
    g2 = jnp.sum(w / diameter_nm**2, axis=-1)  # ∝ ⟨Γ²⟩
    z_average = safe_ratio(w_sum, g1, 0.0)
    pdi = safe_ratio(g2 * w_sum, g1**2, 1.0) - 1.0
    return {
        "diameter_nm": diameter_nm,
        "intensity": safe_ratio(w, w_sum[..., None], 0.0),
        "z_average_nm": z_average,
        "pdi": pdi,
    }


class DLS:
    name = "observable.dls"
    parameters = {"ri_medium": "dimensionless"}
    inputs = dict(POP_UNITS)
    outputs: dict[str, str] = {}
    differentiable = True
    derived_units = {
        "obs/dls_diameter_nm": "nm",
        "obs/dls_intensity": "dimensionless",
        "obs/dls_z_average_nm": "nm",
        "obs/dls_pdi": "dimensionless",
    }
    derived_dims = {"obs/dls_diameter_nm": "pop/bin", "obs/dls_intensity": "pop/bin"}

    def __init__(self, wavelength_nm: float = 633.0, angle_deg: float = 173.0):
        self.wavelength_m = wavelength_nm * 1e-9
        self.angle_rad = float(jnp.deg2rad(angle_deg))

    def rhs(self, state: State, params: Params) -> State:
        return {}

    def timescale(self, state: State, params: Params):
        return jnp.inf

    def derived(self, state: State, params: Params) -> State:
        s = dls_summary(state["pop/n"], current_area(state), params, self.wavelength_m, self.angle_rad)
        return {
            "obs/dls_diameter_nm": s["diameter_nm"],
            "obs/dls_intensity": s["intensity"],
            "obs/dls_z_average_nm": s["z_average_nm"],
            "obs/dls_pdi": s["pdi"],
        }
