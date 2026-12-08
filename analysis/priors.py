"""先验与参数变换。

每个被拟合的参数都从先验构造一个到无约束、标准化空间 z 的变换，使优化器在 z ~ O(1) 上工作：
    lognormal {median, sigma_log10}：z = (log10 θ − log10 median) / σ，先验 z ~ N(0, 1)
    normal    {mean, sd}           ：z = (θ − mean) / sd，             先验 z ~ N(0, 1)
    uniform   {low, high}          ：θ = low + (high − low)·sigmoid(z)，先验 z ~ Logistic(0, 1)
先验写在参数注册表中，数值使用该参数在配置里的单位，这里换算到过程的内部单位。
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from core.params import ParamRegistry
from core.units import WiringError, to_internal


@dataclass(frozen=True)
class Transform:
    name: str
    kind: str
    a: float  # lognormal: log10 median; normal: mean; uniform: low（均为内部单位）
    b: float  # lognormal: sigma_log10;  normal: sd;   uniform: high

    def to_theta(self, z: Array) -> Array:
        if self.kind == "lognormal":
            return 10.0 ** (self.a + self.b * z)
        if self.kind == "normal":
            return self.a + self.b * z
        return self.a + (self.b - self.a) * jax.nn.sigmoid(z)

    def to_z(self, theta: float) -> float:
        if self.kind == "lognormal":
            return float((jnp.log10(theta) - self.a) / self.b)
        if self.kind == "normal":
            return float((theta - self.a) / self.b)
        u = (theta - self.a) / (self.b - self.a)
        if not 0.0 < u < 1.0:
            raise ValueError(f"{self.name}={theta} 超出先验范围 [{self.a}, {self.b}]")
        return float(jnp.log(u / (1.0 - u)))

    def log_prior_z(self, z: Array) -> Array:
        """z 空间中的对数先验密度（uniform 已含变换的 Jacobian）。"""
        if self.kind == "uniform":
            return jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z)
        return -0.5 * z**2 - 0.5 * jnp.log(2 * jnp.pi)


def build_transforms(registry: ParamRegistry, names: list[str], internal_units: dict[str, str]) -> list[Transform]:
    out = []
    for name in names:
        if name not in internal_units:
            raise WiringError(f"参数 {name!r} 没有被模型中的任何过程使用，不能拟合")
        p = registry[name]
        if not p.prior:
            raise WiringError(f"参数 {name!r} 没有先验，不能拟合（设计方案原则 7）")
        f = to_internal(1.0, p.unit, internal_units[name], f"先验 {name}")
        dist = p.prior["dist"]
        if dist == "lognormal":
            t = Transform(name, dist, float(jnp.log10(p.prior["median"] * f)), p.prior["sigma_log10"])
        elif dist == "normal":
            t = Transform(name, dist, p.prior["mean"] * f, p.prior["sd"] * f)
        elif dist == "uniform":
            t = Transform(name, dist, p.prior["low"] * f, p.prior["high"] * f)
        else:
            raise WiringError(f"参数 {name!r}: 不支持的先验分布 {dist!r}")
        out.append(t)
    return out
