"""唯一对外入口：run(config) -> 结果表。

配置格式见 configs/phase1_membrane.json。过程用 "模块路径:类名" 指定，
新增插件只需改配置，不需要改本文件。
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
import pandas as pd

from core.fused import solve, state_units
from core.params import ParamRegistry
from core.process import Process
from core.units import WiringError, to_internal

ROOT = Path(__file__).resolve().parent.parent


def load_process(spec: str) -> Process:
    module_name, _, cls_name = spec.partition(":")
    if not cls_name:
        raise WiringError(f"过程应写成 '模块:类名'，得到 {spec!r}")
    proc = getattr(importlib.import_module(module_name), cls_name)()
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


def run(config: dict[str, Any] | str | Path) -> pd.DataFrame:
    cfg = _load_config(config)
    processes = [load_process(s) for s in cfg["processes"]]

    # 接线：状态字段与参数都换算到过程声明的内部单位
    units = state_units(processes)
    unknown = set(cfg["state"]) - set(units)
    if unknown:
        raise WiringError(f"配置中的状态字段没有任何过程使用：{sorted(unknown)}")
    y0 = {}
    for key, unit in units.items():
        if key not in cfg["state"]:
            raise WiringError(f"初始状态缺少字段 {key!r}")
        entry = cfg["state"][key]
        y0[key] = to_internal(entry["value"], entry["unit"], unit, f"状态 {key}")

    registry = ParamRegistry.from_dict(cfg["params"])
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

    df = pd.DataFrame({"t": np.asarray(ts), **{k: np.asarray(v) for k, v in ys.items()}})
    for proc in sorted(processes, key=lambda p: p.name):
        if hasattr(proc, "derived"):
            for key, val in proc.derived(ys, params).items():
                df[key] = np.asarray(val)

    y0_arr = {k: jnp.asarray(v) for k, v in y0.items()}
    df.attrs = {
        "path": "fused",
        "units": {**units, "t": "s", **{k: u for p in processes for k, u in getattr(p, "derived_units", {}).items()}},
        "timescales_s": {p.name: float(p.timescale(y0_arr, params)) for p in processes},
        "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        "git_commit": _git_commit(),
        "seed": cfg.get("seed"),
    }
    return df
