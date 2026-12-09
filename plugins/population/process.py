"""群体插件的 Process 包装。"""

from __future__ import annotations

import jax.numpy as jnp

from core.process import Params, State
from plugins.membrane.physics import N_A
from plugins.population import physics
from plugins.population.grid import POP_UNITS, check_log_uniform, current_area, safe_ratio

_POP = ("pop/n", "pop/volume", "pop/solute")


def _pop(state: State):
    return state["pop/n"], state["pop/volume"], state["pop/solute"], current_area(state)


class BinaryFission:
    """ν 驱动的二分裂（速率形式，因此可走融合路径、可微）。

    φ（fission_asymmetry，较小子囊泡的面积占比，≤ 1/2）与 ε（fission_leak，分裂时溶质泄漏比例）
    把“对称/不对称”“是否泄漏”等候选机制统一成参数：机制判别 = 这两个参数能否被数据确定。
    """

    name = "population.binary_fission"
    parameters = {
        "f_max": "1/s", "nu_c": "dimensionless", "nu_width": "dimensionless",
        "fission_asymmetry": "dimensionless", "fission_leak": "dimensionless",
    }
    inputs = dict(POP_UNITS)
    outputs = {k: POP_UNITS[k] for k in _POP}
    differentiable = True

    def __init__(self, bins_per_halving: int = 4):
        if bins_per_halving < 1:
            raise ValueError("bins_per_halving 必须 ≥ 1")
        self.m = int(bins_per_halving)

    def validate(self, state: State, params: Params) -> None:
        check_log_uniform(state["pop/area"], self.m)

    def rhs(self, state: State, params: Params) -> State:
        dn, dv, ds = physics.binary_fission(
            *_pop(state), params["f_max"], params["nu_c"], params["nu_width"], self.m,
            params["fission_asymmetry"], params["fission_leak"],
        )
        return {"pop/n": dn, "pop/volume": dv, "pop/solute": ds}

    def timescale(self, state: State, params: Params):
        return 1.0 / params["f_max"]


class PopulationSummary:
    """只读派生量（Step）：群体统计。不写任何状态。"""

    name = "population.summary"
    parameters = {"a_lipid": "um**2"}
    inputs = dict(POP_UNITS)
    outputs: dict[str, str] = {}
    differentiable = True
    derived_units = {
        "pop/nu": "dimensionless",
        "pop/number": "1/m**3",
        "pop/mean_area": "um**2",
        "pop/mean_nu": "dimensionless",
        "pop/membrane_lipid": "mM",
        "pop/edge_fraction": "dimensionless",
    }

    def rhs(self, state: State, params: Params) -> State:
        return {}

    def timescale(self, state: State, params: Params):
        return jnp.inf

    def derived(self, state: State, params: Params) -> State:
        n, vol, _, area = _pop(state)
        nu = physics.bin_reduced_volume(n, vol, area)
        number = n.sum(axis=-1)
        return {
            "pop/nu": nu,
            "pop/number": number,
            "pop/mean_area": safe_ratio((n * area).sum(axis=-1), number, 0.0),
            "pop/mean_nu": safe_ratio((n * nu).sum(axis=-1), number, 0.0),
            "pop/membrane_lipid": (n * area).sum(axis=-1) / params["a_lipid"] / N_A,
            # 落在网格两端的比例：大了说明网格范围不够
            "pop/edge_fraction": safe_ratio(n[..., 0] + n[..., -1], number, 0.0),
        }
