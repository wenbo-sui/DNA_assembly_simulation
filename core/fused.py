"""融合路径：把各过程的 rhs 按连线拼成一个 ODE，用 diffrax 刚性求解器整体积分。

该路径端到端可微，没有算子分裂误差（设计方案“执行路径”一节）。
"""

from __future__ import annotations

from collections.abc import Sequence

import diffrax
import jax.numpy as jnp
from jax import Array

from core.process import Params, Process, State
from core.units import WiringError, same_unit


def state_units(processes: Sequence[Process]) -> dict[str, str]:
    """汇总所有过程声明的状态字段与单位；同一字段单位必须一致。"""
    units: dict[str, str] = {}
    for proc in processes:
        for key, unit in {**proc.inputs, **proc.outputs}.items():
            if key in units and not same_unit(units[key], unit):
                raise WiringError(
                    f"字段 {key!r} 单位冲突：已声明为 {units[key]!r}，{proc.name} 声明为 {unit!r}"
                )
            units.setdefault(key, unit)
    return units


def check_fusable(processes: Sequence[Process]) -> None:
    bad = [p.name for p in processes if not p.differentiable]
    if bad:
        raise WiringError(f"以下过程不可微，不能走融合路径：{bad}")


def build_rhs(processes: Sequence[Process]):
    ordered = sorted(processes, key=lambda p: p.name)

    def rhs(t: Array, y: State, params: Params) -> State:
        dy = {k: jnp.zeros_like(v) for k, v in y.items()}
        for proc in ordered:
            for key, d in proc.rhs(y, params).items():
                if key not in proc.outputs:
                    raise WiringError(f"{proc.name} 写入了未声明的字段 {key!r}")
                dy[key] = dy[key] + d  # 默认合并规则：增量相加
        return dy

    return rhs


def solve(
    processes: Sequence[Process],
    y0: State,
    params: Params,
    ts: Array,
    rtol: float = 1e-8,
    atol: float = 1e-14,
    max_steps: int = 100_000,
) -> State:
    """积分到 ts 中每个时间点，返回 字段 -> 时间序列。"""
    check_fusable(processes)
    missing = set(state_units(processes)) - set(y0)
    if missing:
        raise WiringError(f"初始状态缺少字段：{sorted(missing)}")

    y0 = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in y0.items()}
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(build_rhs(processes)),
        diffrax.Kvaerno5(),
        t0=ts[0],
        t1=ts[-1],
        dt0=None,
        y0=y0,
        args=params,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
        max_steps=max_steps,
    )
    return sol.ys
