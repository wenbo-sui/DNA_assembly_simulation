"""唯一对外入口：run(config) -> xarray.Dataset。

配置格式见 configs/。过程用 "模块:类名" 或 {"spec": "模块:类名", "config": {...}} 指定；
数组型初始状态由 initializers（"模块:函数"）生成。新增插件只改配置，不改本文件。
"""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import xarray as xr

from core.fused import solve, state_units
from core.params import ParamRegistry
from core.process import Process
from core.units import WiringError, to_internal

ROOT = Path(__file__).resolve().parent.parent


def _import(spec: str):
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise WiringError(f"应写成 '模块:名称'，得到 {spec!r}")
    return getattr(importlib.import_module(module_name), attr)


def load_process(entry: str | dict[str, Any]) -> Process:
    spec, kwargs = (entry, {}) if isinstance(entry, str) else (entry["spec"], entry.get("config", {}))
    proc = _import(spec)(**kwargs)
    if not isinstance(proc, Process):
        raise WiringError(f"{spec} 没有实现 Process 接口")
    return proc


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _load_config(config: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(config, dict):
        return config
    return json.loads(Path(config).read_text())


def _initial_state(cfg: dict[str, Any], units: dict[str, str], registry: ParamRegistry) -> dict:
    """合并显式状态与初始化器的输出，并换算到过程声明的内部单位。"""
    raw: dict[str, tuple[Any, str, str]] = {}  # key -> (value, unit, 来源说明)
    for key, entry in cfg.get("state", {}).items():
        raw[key] = (entry["value"], entry["unit"], "state")
    for init in cfg.get("initializers", []):
        produced = _import(init["from"])(registry=registry, **init.get("args", {}))
        for key, (value, unit) in produced.items():
            if key in raw:
                raise WiringError(f"字段 {key!r} 被重复初始化（{raw[key][2]} 与 {init['from']}）")
            raw[key] = (value, unit, init["from"])

    unknown = set(raw) - set(units)
    if unknown:
        raise WiringError(f"配置中的状态字段没有任何过程使用：{sorted(unknown)}")
    y0 = {}
    for key, unit in units.items():
        if key not in raw:
            raise WiringError(f"初始状态缺少字段 {key!r}")
        value, src_unit, _ = raw[key]
        factor = to_internal(1.0, src_unit, unit, f"状态 {key}")
        y0[key] = np.asarray(value, dtype=np.float64) * factor
    return y0


def _to_dataset(ts, fields: dict[str, Any], units: dict[str, str], dims_of: dict[str, str]) -> xr.Dataset:
    """一维字段维度为 t；二维字段为 (t, 维度)，维度名默认取 "<前缀>/bin"，可由过程的 derived_dims 指定。"""
    data_vars = {}
    for key, val in fields.items():
        arr = np.asarray(val)
        dims = ("t",) if arr.ndim == 1 else ("t", dims_of.get(key, f"{key.split('/')[0]}/bin"))
        data_vars[key] = xr.Variable(dims, arr, attrs={"units": units.get(key, "")})
    return xr.Dataset(data_vars, coords={"t": ("t", np.asarray(ts), {"units": "s"})})


def run(config: dict[str, Any] | str | Path) -> xr.Dataset:
    cfg = _load_config(config)
    processes = [load_process(e) for e in cfg["processes"]]
    registry = ParamRegistry.from_dict(cfg["params"])

    units = state_units(processes)
    y0 = _initial_state(cfg, units, registry)

    required: dict[str, str] = {}
    for proc in processes:
        required.update(proc.parameters)
    params = {k: jnp.asarray(v) for k, v in registry.resolve(required).items()}

    t_cfg = cfg["time"]
    t_end = to_internal(t_cfg["t_end"]["value"], t_cfg["t_end"]["unit"], "s", "time.t_end")
    ts = jnp.linspace(0.0, t_end, int(t_cfg["n_points"]))

    if any(not p.differentiable for p in processes):
        raise NotImplementedError("编排路径（含随机过程或事件）在第二阶段实现")
    ys = solve(processes, y0, params, ts, **cfg.get("solver", {}))

    fields = dict(ys)
    all_units = dict(units)
    dims_of: dict[str, str] = {}
    for proc in sorted(processes, key=lambda p: p.name):
        if hasattr(proc, "derived"):
            fields.update(proc.derived(ys, params))
            all_units.update(getattr(proc, "derived_units", {}))
            dims_of.update(getattr(proc, "derived_dims", {}))

    ds = _to_dataset(ts, fields, all_units, dims_of)
    y0_arr = {k: jnp.asarray(v) for k, v in y0.items()}
    ds.attrs = {
        "path": "fused",
        "timescales_s": json.dumps({p.name: float(p.timescale(y0_arr, params)) for p in processes}),
        "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        "git_commit": _git_commit(),
        "seed": str(cfg.get("seed")),
    }
    return ds
