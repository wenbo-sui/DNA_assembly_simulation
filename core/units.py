"""单位处理。pint 只在接线和读配置时使用，运行时数组不带单位。"""

from __future__ import annotations

import pint

ureg = pint.UnitRegistry()


class WiringError(ValueError):
    """接线阶段发现的错误：单位不匹配、缺少字段、参数缺失等。"""


def to_internal(value: float, unit: str, internal_unit: str, what: str) -> float:
    """把 value[unit] 换算成 internal_unit 下的数值。"""
    try:
        return float(ureg.Quantity(value, unit).to(internal_unit).magnitude)
    except pint.DimensionalityError as e:
        raise WiringError(f"{what}: 单位 {unit!r} 无法换算为 {internal_unit!r}") from e
    except pint.UndefinedUnitError as e:
        raise WiringError(f"{what}: 无法识别的单位 {e}") from e


def same_unit(a: str, b: str) -> bool:
    return ureg.Unit(a) == ureg.Unit(b)
