"""膜插件的 Process 包装：只声明端口、单位和参数，物理在 physics.py。"""

from __future__ import annotations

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
