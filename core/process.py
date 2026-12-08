"""过程接口契约。

状态是扁平字典：路径字符串（如 "ves/area"）-> 标量或数组，数值都处于过程声明的内部单位。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from jax import Array

State = dict[str, Array]
Params = dict[str, Array]


@runtime_checkable
class Process(Protocol):
    #: 唯一名称，也决定同一时刻多个过程的执行顺序（字典序）
    name: str
    #: 参数名 -> 内部单位
    parameters: dict[str, str]
    #: 读取的状态路径 -> 内部单位
    inputs: dict[str, str]
    #: 写入（给出时间导数）的状态路径 -> 内部单位
    outputs: dict[str, str]
    #: 本过程是否可以求梯度
    differentiable: bool

    def rhs(self, state: State, params: Params) -> State:
        """返回 outputs 中各字段的时间导数（内部单位 / s）。必须是纯函数。"""
        ...

    def timescale(self, state: State, params: Params) -> Array:
        """本过程的特征时间（s），用于步长与耦合检查。"""
        ...


class HasDerived(Protocol):
    def derived(self, state: State, params: Params) -> State:
        """只读派生量（Step），如约化体积。"""
        ...


class HasValidate(Protocol):
    def validate(self, state: State, params: Params) -> None:
        """在积分前用具体的初始状态检查前提条件（如网格），不满足时抛出 WiringError。"""
        ...
