"""用模型自身生成带噪声的模拟数据：在拿到真实数据前验证推断流程，并检查可辨识性。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.problem import InferenceProblem


def generate(problem: InferenceProblem, truth: dict[str, float], seed: int) -> pd.DataFrame:
    """按各观测量的噪声模型采样。truth 为内部单位的参数值（未给出的用模型默认值）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for exp in problem.experiments:
        pred = problem.predict(exp, truth)
        for name, spec in problem.observables.items():
            m = np.asarray(pred[name])
            nz = spec["noise"]
            if nz["model"] == "proportional_gaussian":
                v = m + rng.normal(size=m.shape) * (nz["rel_sigma"] * np.abs(m) + nz["floor"])
            elif nz["model"] == "lognormal":
                v = m * np.exp(nz["sigma_log"] * rng.normal(size=m.shape))
            else:
                raise ValueError(nz["model"])
            for t, val in zip(problem.obs_times[name], v):
                rows.append({"experiment": exp.id, "observable": name, "t_s": float(t), "value": float(val)})
    return pd.DataFrame(rows)
