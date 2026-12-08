"""端到端：run(config) 从 JSON 到结果表。"""

import json

import numpy as np
import pytest

from core.run import run
from core.units import WiringError


def test_phase1_run_end_to_end(phase1_config):
    ds = run(phase1_config)
    assert float(ds["t"][-1]) == pytest.approx(1200.0)
    assert ds["ves/area"].attrs["units"] == "um**2"

    # 1 mM 胶束 + 1 mM 膜脂：脂质全部并入后面积翻倍；体积受溶质约束不变 → ν 降到 2^{-3/2}
    area, nu = ds["ves/area"].values, ds["ves/nu"].values
    assert area[-1] == pytest.approx(2 * area[0], rel=1e-3)
    assert nu[0] == pytest.approx(1.0, rel=1e-3)
    assert nu[-1] == pytest.approx(2**-1.5, rel=1e-3)
    assert np.all(np.diff(nu) <= 1e-12)

    # 渗透弛豫远快于膜生长：两者时间尺度应被记录且相差两个量级以上
    ts = json.loads(ds.attrs["timescales_s"])
    assert ts["membrane.micelle_incorporation"] / ts["membrane.osmotic_volume"] > 100
    assert ds.attrs["path"] == "fused"


def test_run_is_reproducible(phase1_config):
    a, b = run(phase1_config), run(phase1_config)
    assert a.identical(b)
    assert a.attrs["config_sha256"] == b.attrs["config_sha256"]


def test_unused_state_field_rejected(phase1_config):
    phase1_config["state"]["ves/typo"] = {"value": 1.0, "unit": "um"}
    with pytest.raises(WiringError, match="没有任何过程使用"):
        run(phase1_config)
