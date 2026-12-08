"""参数注册表：每个参数带值、单位、来源和先验（设计方案原则 7）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.units import WiringError, to_internal

SOURCES = ("literature", "fit", "offline", "estimate")


@dataclass(frozen=True)
class Param:
    name: str
    value: float
    unit: str
    source: str
    ref: str = ""
    prior: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise WiringError(f"参数 {self.name}: source 必须是 {SOURCES} 之一，得到 {self.source!r}")


class ParamRegistry:
    def __init__(self, params: dict[str, Param]):
        self._params = params

    @classmethod
    def from_dict(cls, raw: dict[str, dict[str, Any]]) -> "ParamRegistry":
        return cls({name: Param(name=name, **entry) for name, entry in raw.items()})

    def __getitem__(self, name: str) -> Param:
        return self._params[name]

    def __contains__(self, name: str) -> bool:
        return name in self._params

    def resolve(self, required: dict[str, str]) -> dict[str, float]:
        """按过程声明的内部单位取出参数数值。required: 参数名 -> 内部单位。"""
        out: dict[str, float] = {}
        for name, internal_unit in required.items():
            if name not in self._params:
                raise WiringError(f"缺少参数 {name!r}")
            p = self._params[name]
            out[name] = to_internal(p.value, p.unit, internal_unit, f"参数 {name}")
        return out
