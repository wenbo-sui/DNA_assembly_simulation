import pytest

from core.params import ParamRegistry
from core.units import WiringError


def test_unit_conversion_to_internal():
    reg = ParamRegistry.from_dict(
        {"a": {"value": 0.15, "unit": "nm**2", "source": "estimate"},
         "n": {"value": 1e15, "unit": "1/L", "source": "estimate"}}
    )
    vals = reg.resolve({"a": "um**2", "n": "1/m**3"})
    assert vals["a"] == pytest.approx(1.5e-7)
    assert vals["n"] == pytest.approx(1e18)


def test_dimension_mismatch_rejected():
    reg = ParamRegistry.from_dict({"a": {"value": 1.0, "unit": "nm", "source": "estimate"}})
    with pytest.raises(WiringError, match="无法换算"):
        reg.resolve({"a": "um**2"})


def test_missing_param_rejected():
    with pytest.raises(WiringError, match="缺少参数"):
        ParamRegistry.from_dict({}).resolve({"a": "s"})


def test_source_must_be_known():
    with pytest.raises(WiringError, match="source"):
        ParamRegistry.from_dict({"a": {"value": 1.0, "unit": "s", "source": "guess"}})
