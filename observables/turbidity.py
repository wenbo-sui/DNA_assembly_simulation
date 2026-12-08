"""浊度观测模型（UV-vis“吸光度”）。"""

from __future__ import annotations

import jax.numpy as jnp

from core.process import Params, State
from observables import optics
from plugins.population.grid import POP_UNITS, current_area

LN10 = jnp.log(10.0)


def turbidity_od(n: jnp.ndarray, area_um2: jnp.ndarray, params: Params,
                 wavelength_m: float, path_length_m: float) -> jnp.ndarray:
    """群体浊度，以仪器读数（以 10 为底的光密度）表示：OD = τ L / ln 10，τ = Σ nᵢ C_sca,i。

    n：各档数密度（1/m³）；area_um2：各档当前面积（µm²）。
    """
    area = area_um2 * 1e-12
    radius = jnp.sqrt(area / (4.0 * jnp.pi))
    k = optics.wavenumber(wavelength_m, params["ri_medium"])
    ri_rel = params["ri_membrane"] / params["ri_medium"]
    c_sca = optics.shell_cross_section(radius, area, k, ri_rel, params["d_membrane"])
    tau = jnp.sum(n * c_sca, axis=-1)  # 1/m
    return tau * path_length_m / LN10


class Turbidity:
    """仪器设置（波长、光程）是配置，不是参数；折射率和膜厚是带来源的参数。"""

    name = "observable.turbidity"
    parameters = {"ri_medium": "dimensionless", "ri_membrane": "dimensionless", "d_membrane": "m"}
    inputs = dict(POP_UNITS)
    outputs: dict[str, str] = {}
    differentiable = True
    derived_units = {"obs/turbidity_od": "dimensionless"}

    def __init__(self, wavelength_nm: float = 400.0, path_length_cm: float = 1.0):
        self.wavelength_m = wavelength_nm * 1e-9
        self.path_length_m = path_length_cm * 1e-2

    def rhs(self, state: State, params: Params) -> State:
        return {}

    def timescale(self, state: State, params: Params):
        return jnp.inf

    def derived(self, state: State, params: Params) -> State:
        od = turbidity_od(state["pop/n"], current_area(state), params,
                          self.wavelength_m, self.path_length_m)
        return {"obs/turbidity_od": od}
