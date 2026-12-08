"""初始化器：生成分档群体的初始状态。"""

from __future__ import annotations

import numpy as np

from core.params import ParamRegistry
from plugins.membrane.physics import N_A
from plugins.population.grid import POP_UNITS


def lognormal_vesicles(
    registry: ParamRegistry,
    median_diameter_nm: float,
    sigma_ln_diameter: float,
    lipid_mM: float,
    bins_per_halving: int = 4,
    halvings_below: int = 4,
    halvings_above: int = 4,
) -> dict[str, tuple[np.ndarray, str]]:
    """直径对数正态分布的球形囊泡，处于渗透平衡，膜脂总量为 lipid_mM。

    网格以中位面积为中心，向下 halvings_below 次减半、向上 halvings_above 次加倍。
    """
    p = registry.resolve({"a_lipid": "um**2", "c_out": "mM"})
    m = bins_per_halving
    r_med = median_diameter_nm / 2e3  # µm
    a_med = 4 * np.pi * r_med**2
    k = np.arange(-halvings_below * m, halvings_above * m + 1)
    area = a_med * 2.0 ** (k / m)

    sigma_ln_area = 2 * sigma_ln_diameter
    w = np.exp(-0.5 * (np.log(area / a_med) / sigma_ln_area) ** 2)
    # 膜脂浓度（mM = mol/m³）= Σ n A / (a_lipid N_A)
    n = w * lipid_mM * p["a_lipid"] * N_A / np.sum(w * area)

    v_each = area**1.5 / (6 * np.sqrt(np.pi))  # 球形：ν = 1
    volume = n * v_each
    solute = p["c_out"] * volume  # amol/µm³ = mM → 渗透平衡

    values = {
        "pop/area": area, "pop/log_shift": np.float64(0.0),
        "pop/n": n, "pop/volume": volume, "pop/solute": solute,
    }
    return {k: (v, POP_UNITS[k]) for k, v in values.items()}
