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
            if problem.is_microscopy(name):
                pred_m = {**pred[name], "prob": problem.microscopy_cell_probs(name, pred[name]["prob"])}
                rows += _sample_microscopy(rng, exp.id, name, spec, problem.obs_times[name], pred_m)
                continue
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


def _sample_microscopy(rng, exp_id, name, spec, times, pred) -> list[dict]:
    """每个时间点拍 fields_per_time 个视野：视野计数 ~ Poisson，测量到的全部囊泡按格子概率多项分布。"""
    rows = []
    prob, count = np.asarray(pred["prob"]), np.asarray(pred["count"])
    for k, t in enumerate(times):
        fields = rng.poisson(count[k], size=spec["fields_per_time"])
        p = np.clip(prob[k], 0, None)
        cells = rng.multinomial(int(fields.sum()), p / p.sum())
        rows += [{"experiment": exp_id, "observable": f"{name}/fields", "t_s": float(t), "index": i, "value": float(c)}
                 for i, c in enumerate(fields)]
        rows += [{"experiment": exp_id, "observable": f"{name}/cells", "t_s": float(t), "index": i, "value": float(c)}
                 for i, c in enumerate(cells) if c > 0]
    return rows
