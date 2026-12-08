"""融合路径：把各过程的 rhs 按连线拼成一个 ODE，用 diffrax 刚性求解器整体积分。

该路径端到端可微，没有算子分裂误差（设计方案“执行路径”一节）。
"""

from __future__ import annotations

from collections.abc import Sequence

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from core.process import Params, Process, State
from core.units import WiringError, same_unit


SOLVERS = {"Kvaerno5": diffrax.Kvaerno5, "Tsit5": diffrax.Tsit5}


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
    method: str = "Kvaerno5",
) -> State:
    """积分到 ts 中每个时间点，返回 字段 -> 时间序列。

    梯度通过对整个自适应求解过程反向传播得到，其精度受 rtol/atol 限制：
    默认容差下相对误差可达 1e-3 量级，做参数推断或可辨识性分析时应收紧到 rtol≈1e-11。

    method：Kvaerno5（隐式，刚性问题，默认）或 Tsit5（显式，非刚性时快得多）。
    """
    if method not in SOLVERS:
        raise WiringError(f"未知求解器 {method!r}，可选 {sorted(SOLVERS)}")
    check_fusable(processes)
    missing = set(state_units(processes)) - set(y0)
    if missing:
        raise WiringError(f"初始状态缺少字段：{sorted(missing)}")

    validate(processes, y0, params)
    y0 = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in y0.items()}

    # 按字段无量纲化：各字段除以自身初始最大幅值。状态量级跨度很大（数密度 ~1e17，
    # 面积 ~1e-3）时，不缩放会让误差范数和 Newton 迭代失效。atol 因此是相对于字段量级的。
    scale = {k: _field_scale(v) for k, v in y0.items()}
    rhs = build_rhs(processes)

    def scaled_rhs(t, u, args):
        dy = rhs(t, {k: u[k] * scale[k] for k in u}, args)
        return {k: dy[k] / scale[k] for k in dy}

    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(scaled_rhs),
        SOLVERS[method](),
        t0=ts[0],
        t1=ts[-1],
        dt0=None,
        y0={k: v / scale[k] for k, v in y0.items()},
        args=params,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
        max_steps=max_steps,
    )
    return {k: v * scale[k] for k, v in sol.ys.items()}


def validate(processes: Sequence[Process], y0: State, params: Params) -> None:
    """用具体的初始状态检查各过程的前提条件。初始状态是 tracer（如对 y0 求导）时跳过，
    这种情况下由接线阶段（core.run.prepare）负责检查。"""
    try:
        concrete = {k: np.asarray(v) for k, v in y0.items()}
    except jax.errors.TracerArrayConversionError:
        return
    for proc in processes:
        if hasattr(proc, "validate"):
            proc.validate(concrete, params)


def _field_scale(v: Array) -> Array:
    """字段的特征量级（常数，不参与求导）。全零字段取 1。"""
    m = jax.lax.stop_gradient(jnp.max(jnp.abs(v))) if v.size else jnp.asarray(0.0)
    return jnp.where(m > 0, m, 1.0)
