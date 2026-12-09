"""真实显微镜数据 → 推断用的整洁计数表。

输入（每个测量到的囊泡一行，来自 Cellpose / StarDist / Fiji 等分割结果）：
    experiment, t_s, field, diameter_um, aspect_ratio
    diameter_um 为投影面积的等效直径 √(4·面积/π)；aspect_ratio 为长轴/短轴（≥ 1）。
另需一张视野表（每个拍摄的视野一行，包括没有囊泡的视野）：
    experiment, t_s, field
输出列：experiment, observable, t_s, index, value
    "<observable>/cells"：格子计数，index = 直径格 × N_aspect + 长宽比格
    "<observable>/fields"：每个视野的检测数，index = 视野在该时间点内的序号
直径落在分格范围之外的囊泡既不计入格子，也不计入视野计数，与观测模型的“测量窗口”一致。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VESICLE_COLUMNS = {"experiment", "t_s", "field", "diameter_um", "aspect_ratio"}
FIELD_COLUMNS = {"experiment", "t_s", "field"}


def to_counts(vesicles: pd.DataFrame, fields: pd.DataFrame, diameter_edges: list[float],
              aspect_edges: list[float], observable: str = "microscopy") -> pd.DataFrame:
    for df, cols, label in ((vesicles, VESICLE_COLUMNS, "囊泡表"), (fields, FIELD_COLUMNS, "视野表")):
        missing = cols - set(df.columns)
        if missing:
            raise ValueError(f"{label}缺少列：{sorted(missing)}")
    d_edges, a_edges = np.asarray(diameter_edges), np.asarray(aspect_edges)
    v = vesicles.copy()
    v = v[(v.diameter_um >= d_edges[0]) & (v.diameter_um < d_edges[-1])]  # 与观测模型的“窗口”一致
    v["d_bin"] = np.searchsorted(d_edges, v.diameter_um, side="right") - 1
    v["a_bin"] = np.clip(np.searchsorted(a_edges, v.aspect_ratio, side="right") - 1, 0, len(a_edges) - 2)
    v["cell"] = v.d_bin * (len(a_edges) - 1) + v.a_bin

    unknown = v.merge(fields, on=["experiment", "t_s", "field"], how="left", indicator=True)
    if (unknown["_merge"] != "both").any():
        raise ValueError("囊泡表中有视野不在视野表里")

    rows = []
    for (exp, t), group in fields.groupby(["experiment", "t_s"]):
        vt = v[(v.experiment == exp) & (v.t_s == t)]
        per_field = vt.groupby("field").size()
        for i, f in enumerate(sorted(group.field)):
            rows.append({"experiment": exp, "observable": f"{observable}/fields", "t_s": float(t),
                         "index": i, "value": float(per_field.get(f, 0))})
        for cell, c in vt.groupby("cell").size().items():
            rows.append({"experiment": exp, "observable": f"{observable}/cells", "t_s": float(t),
                         "index": int(cell), "value": float(c)})
    return pd.DataFrame(rows)
