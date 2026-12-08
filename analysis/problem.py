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
        self.obs_times = {
            name: np.arange(0.0, t_end + 1e-9, to_internal(o["every"]["value"], o["every"]["unit"], "s", name))
            for name, o in self.observables.items()
        }
        self.t_union = np.unique(np.concatenate(list(self.obs_times.values())))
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
            out[name] = fields[name][idx]
        return out

    # ---- 数据与似然 ----
    def set_data(self, data: pd.DataFrame) -> None:
        missing = {"experiment", "observable", "t_s", "value"} - set(data.columns)
        if missing:
            raise ValueError(f"数据表缺少列：{sorted(missing)}")
        self.data = data.sort_values(["experiment", "observable", "t_s"]).reset_index(drop=True)
        self._data_arrays = {}
        for exp in self.experiments:
            for name, times in self.obs_times.items():
                d = self.data[(self.data.experiment == exp.id) & (self.data.observable == name)]
                if len(d) == 0:
                    continue
                if not np.allclose(d.t_s.to_numpy(), times):
                    raise ValueError(f"{exp.id}/{name}: 数据时间点与配置的采样间隔不一致")
                self._data_arrays[(exp.id, name)] = jnp.asarray(d.value.to_numpy())

    def _loglik_obs(self, name: str, model: Array, data: Array) -> Array:
        spec = self.observables[name]["noise"]
        if spec["model"] == "proportional_gaussian":
            return noise.proportional_gaussian_loglik(model, data, spec["rel_sigma"], spec["floor"])
        if spec["model"] == "lognormal":
            return noise.lognormal_loglik(model, data, spec["sigma_log"])
        raise WiringError(f"未知噪声模型 {spec['model']!r}")

    def loglik(self, theta: dict[str, Array], role: str = "fit") -> Array:
        if self.data is None:
            raise RuntimeError("先调用 set_data")
        total = jnp.asarray(0.0)
        for exp in self.experiments:
            if exp.role != role:
                continue
            pred = self.predict(exp, theta)
            for name in self.observables:
                key = (exp.id, name)
                if key in self._data_arrays:
                    total = total + self._loglik_obs(name, pred[name], self._data_arrays[key])
        return total

    def neg_loglik_z(self, z: Array) -> Array:
        return -self.loglik(self.theta_from_z(z))

    def neg_log_post_z(self, z: Array) -> Array:
        return self.neg_loglik_z(z) - self.log_prior(z)

    def n_observations(self, role: str = "fit") -> int:
        ids = {e.id for e in self.experiments if e.role == role}
        return int(self.data.experiment.isin(ids).sum())
