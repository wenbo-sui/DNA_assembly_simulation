"""端到端：run(config) 从 JSON 到结果表。"""

import numpy as np
import pytest

from core.run import run
from core.units import WiringError


def test_phase1_run_end_to_end(phase1_config):
    df = run(phase1_config)
    assert list(df.columns[:1]) == ["t"]
    assert df["t"].iloc[-1] == pytest.approx(1200.0)

    # 1 mM 胶束 + 1 mM 膜脂：脂质全部并入后面积翻倍；体积受溶质约束不变 → ν 降到 2^{-3/2}
    a0 = df["ves/area"].iloc[0]
    assert df["ves/area"].iloc[-1] == pytest.approx(2 * a0, rel=1e-3)
    assert df["ves/nu"].iloc[0] == pytest.approx(1.0, rel=1e-3)
    assert df["ves/nu"].iloc[-1] == pytest.approx(2**-1.5, rel=1e-3)
    assert np.all(np.diff(df["ves/nu"]) <= 1e-12)

    # 渗透弛豫远快于膜生长：两者时间尺度应被记录且相差两个量级以上
    ts = df.attrs["timescales_s"]
    assert ts["membrane.micelle_incorporation"] / ts["membrane.osmotic_volume"] > 100
    assert df.attrs["path"] == "fused"


def test_run_is_reproducible(phase1_config):
    a, b = run(phase1_config), run(phase1_config)
    assert a.equals(b)
    assert a.attrs["config_sha256"] == b.attrs["config_sha256"]


def test_unused_state_field_rejected(phase1_config):
    phase1_config["state"]["ves/typo"] = {"value": 1.0, "unit": "um"}
    with pytest.raises(WiringError, match="没有任何过程使用"):
        run(phase1_config)
