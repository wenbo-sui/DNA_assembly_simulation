"""推断问题：多组实验条件 + 整洁数据表 + 噪声模型 → 对数似然。

数据表（pandas）列：experiment, observable, t_s, value。每组实验对应一份由模型配置派生的模拟配置
（设计方案“数据接口”）。
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array

from analysis.priors import Transform, build_transforms
from core.run import Prepared, prepare
from core.units import WiringError, to_internal
from observables import noise

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Experiment:
    id: str
    role: str  # "fit" 或 "holdout"
    model: Prepared


def _load(path_or_dict) -> dict[str, Any]:
    if isinstance(path_or_dict, dict):
        return path_or_dict
    return json.loads((ROOT / path_or_dict).read_text())


class InferenceProblem:
    def __init__(self, config: dict[str, Any] | str):
        self.config = cfg = _load(config)
        base = _load(cfg["model"])
        if "solver" in cfg:
            base = {**base, "solver": cfg["solver"]}

        self.experiments: list[Experiment] = []
        for exp in cfg["experiments"]:
            model_cfg = copy.deepcopy(base)
            model_cfg["state"] = {**model_cfg.get("state", {}), **exp.get("state", {})}
            model = prepare(model_cfg)
            excluded = set(cfg.get("exclude_processes", []))
            unknown = excluded - {p.name for p in model.processes}
            if unknown:
                raise WiringError(f"exclude_processes 中的过程不存在：{sorted(unknown)}")
            model.processes = [p for p in model.processes if p.name not in excluded]
            self.experiments.append(Experiment(exp["id"], exp.get("role", "fit"), model))

        ref = self.experiments[0].model
        self.fit_names: list[str] = list(cfg["fit"])
        self.transforms: list[Transform] = build_transforms(ref.registry, self.fit_names, ref.param_units)

        self.observables: dict[str, dict[str, Any]] = cfg["observations"]
        t_end = float(ref.ts[-1])
        self.obs_times = {}
        for name, o in self.observables.items():
            if "times" in o:
                f = to_internal(1.0, o["times"]["unit"], "s", name)
                self.obs_times[name] = np.asarray(o["times"]["values"], dtype=np.float64) * f
            else:
                step = to_internal(o["every"]["value"], o["every"]["unit"], "s", name)
                self.obs_times[name] = np.arange(0.0, t_end + 1e-9, step)
            if self.obs_times[name].max() > t_end + 1e-9:
                raise WiringError(f"{name}: 观测时间超出模拟时长")
        if any(ts.min() < 0.0 for ts in self.obs_times.values()):
            raise WiringError("观测时间不能为负")
        # core.fused.solve 以 ts[0] 作为初始状态 y0 的起始时刻 t0；必须始终包含 t = 0.0
        self.t_union = np.unique(np.concatenate([np.array([0.0]), *self.obs_times.values()]))
        self.data: pd.DataFrame | None = None

    # ---- 参数 ----
    def theta_from_z(self, z: Array) -> dict[str, Array]:
        return {t.name: t.to_theta(z[i]) for i, t in enumerate(self.transforms)}

    def z_from_theta(self, theta: dict[str, float]) -> np.ndarray:
        return np.array([t.to_z(theta[t.name]) for t in self.transforms])

    def log_prior(self, z: Array) -> Array:
        return sum(t.log_prior_z(z[i]) for i, t in enumerate(self.transforms))

    def default_theta(self) -> dict[str, float]:
        p = self.experiments[0].model.params
        return {n: float(p[n]) for n in self.fit_names}

    # ---- 模拟观测 ----
    def predict(self, exp: Experiment, theta: dict[str, Array]) -> dict[str, Array]:
        """在各观测量自己的采样时间点上给出模型预测。"""
        fields = exp.model.simulate(theta, jnp.asarray(self.t_union))
        out = {}
        for name, times in self.obs_times.items():
            idx = np.searchsorted(self.t_union, times)
            if self.is_microscopy(name):
                spec = self.observables[name]
                out[name] = {"prob": fields[spec["prob"]][idx], "count": fields[spec["count"]][idx]}
            else:
                out[name] = fields[name][idx]
        return out

    def is_microscopy(self, name: str) -> bool:
        return self.observables[name].get("kind") == "microscopy"

    # ---- 数据与似然 ----
    def set_data(self, data: pd.DataFrame) -> None:
        missing = {"experiment", "observable", "t_s", "value"} - set(data.columns)
        if missing:
            raise ValueError(f"数据表缺少列：{sorted(missing)}")
        self.data = data.sort_values(["experiment", "observable", "t_s"]).reset_index(drop=True)
        self._data_arrays = {}
        for exp in self.experiments:
            for name, times in self.obs_times.items():
                if self.is_microscopy(name):
                    arrays = self._microscopy_arrays(exp.id, name, times)
                    if arrays is not None:
                        self._data_arrays[(exp.id, name)] = arrays
                    continue
                d = self.data[(self.data.experiment == exp.id) & (self.data.observable == name)]
                if len(d) == 0:
                    continue
                if not np.allclose(d.t_s.to_numpy(), times):
                    raise ValueError(f"{exp.id}/{name}: 数据时间点与配置的采样间隔不一致")
                self._data_arrays[(exp.id, name)] = jnp.asarray(d.value.to_numpy())

    def _microscopy_arrays(self, exp_id: str, name: str, times: np.ndarray):
        """显微镜数据：observable = "<name>/cells"（列 index = 格子号）与 "<name>/fields"（index = 视野号）。"""
        d = self.data[self.data.experiment == exp_id]
        cells = d[d.observable == f"{name}/cells"]
        fields = d[d.observable == f"{name}/fields"]
        if len(cells) == 0 and len(fields) == 0:
            return None
        if "index" not in d.columns:
            raise ValueError("显微镜数据需要 index 列（格子号或视野号）")
        n_cells = self._n_cells(name)
        cell_counts = np.zeros((len(times), n_cells))
        field_counts = []
        for k, t in enumerate(times):
            ck = cells[np.isclose(cells.t_s, t)]
            cell_counts[k, ck["index"].astype(int).to_numpy()] = ck.value.to_numpy()
            fk = fields[np.isclose(fields.t_s, t)].sort_values("index")
            field_counts.append(fk.value.to_numpy())
        lengths = [len(f) for f in field_counts]
        if min(lengths) == 0:
            raise ValueError(f"{exp_id}/{name}: 存在没有任何视野记录的观测时间点")
        max_fields = max(lengths)
        padded = np.zeros((len(times), max_fields), dtype=np.float64)
        mask = np.zeros((len(times), max_fields), dtype=np.float64)
        for k, fk in enumerate(field_counts):
            padded[k, : len(fk)] = fk
            mask[k, : len(fk)] = 1.0
        return {
            "cells": jnp.asarray(cell_counts),
            "fields": jnp.asarray(padded),
            "field_mask": jnp.asarray(mask),
        }

    def microscopy_cell_probs(self, name: str, prob: Array) -> Array:
        """混入离群成分：一小部分被测对象（杂质、聚集体、分割错误）均匀落在所有格子。

        这同时让似然有下界：模型预测概率近乎为零的格子里出现计数时，log p 的导数不会爆炸
        （否则在远离最优点处梯度可达 1e10，优化器无法起步）。
        """
        eta = self.observables[name].get("outlier_fraction", 0.0)
        return (1.0 - eta) * prob + eta / prob.shape[-1]

    def _n_cells(self, name: str) -> int:
        spec = self.observables[name]
        proc = next(p for p in self.experiments[0].model.processes if spec["prob"] in getattr(p, "derived_units", {}))
        return proc.n_cells

    def _loglik_obs(self, name: str, model, data) -> Array:
        if self.is_microscopy(name):
            prob = self.microscopy_cell_probs(name, model["prob"])
            return noise.multinomial_loglik(prob, data["cells"]) + noise.poisson_loglik(
                model["count"][:, None], data["fields"], mask=data.get("field_mask")
            )
        spec = self.observables[name]["noise"]
        if spec["model"] == "proportional_gaussian":
            return noise.proportional_gaussian_loglik(model, data, spec["rel_sigma"], spec["floor"])
        if spec["model"] == "lognormal":
            return noise.lognormal_loglik(model, data, spec["sigma_log"])
        raise WiringError(f"未知噪声模型 {spec['model']!r}")

    @property
    def data_arrays(self) -> dict:
        """当前数据（pytree）。jit 编译的目标函数必须把它作为参数传入：
        若在闭包里读取 self._data_arrays，数据会在第一次编译时被固化为常量，之后的 set_data 不再生效。"""
        if self.data is None:
            raise RuntimeError("先调用 set_data")
        return self._data_arrays

    def loglik(self, theta: dict[str, Array], role: str = "fit", data: dict | None = None) -> Array:
        data = self.data_arrays if data is None else data
        total = jnp.asarray(0.0)
        for exp in self.experiments:
            if exp.role != role:
                continue
            pred = self.predict(exp, theta)
            for name in self.observables:
                key = (exp.id, name)
                if key in data:
                    total = total + self._loglik_obs(name, pred[name], data[key])
        return total

    def neg_loglik_z(self, z: Array, data: dict | None = None) -> Array:
        return -self.loglik(self.theta_from_z(z), data=data)

    def neg_log_post_z(self, z: Array, data: dict | None = None) -> Array:
        return self.neg_loglik_z(z, data) - self.log_prior(z)

    def n_observations(self, role: str = "fit") -> int:
        """当前似然实际使用的观测点数；显微镜数据按“窗口内被测囊泡数 + 有效视野数”计。"""
        data = self.data_arrays
        total = 0
        for exp in self.experiments:
            if exp.role != role:
                continue
            for name in self.observables:
                key = (exp.id, name)
                if key not in data:
                    continue
                arr = data[key]
                if self.is_microscopy(name):
                    n_fields = int(jnp.sum(arr["field_mask"])) if "field_mask" in arr else int(arr["fields"].size)
                    total += n_fields + int(jnp.sum(arr["cells"]))
                else:
                    total += int(arr.size)
        return total
