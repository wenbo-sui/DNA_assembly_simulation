"""运行油酸囊泡 ODE + DNA 纳米管变体积 Gillespie 混合模拟，定量对比候选机制：
- M1_capture:     纳米管先在体相成核生长 → 囊泡闭合瞬间按刚性杆排斥捕获 → 腔内变体积弛豫；
- M2_encapsulate: DNA tile 单体先被闭合囊泡包封 → 在动态变体积腔内经 Gillespie 成核与生长；
- M3_concurrent:  体相成管捕获与腔内成核生长同时允许的广义并发竞争。

并执行“改变油酸胶束投加量 M0”动力学时间竞赛扫描，输出可直接与配对 T/F 显微镜实验比对的统计表。

用法：
    poetry run python analysis/run_coassembly_mechanisms.py [--quick]
输出：
    output/analysis/coassembly_mechanisms/time_series_comparison.csv
    output/analysis/coassembly_mechanisms/micelle_sweep_240min.csv
    output/analysis/coassembly_mechanisms/summary.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import core  # noqa: F401  启用 JAX float64
from plugins.dna_nanotube.hybrid import MECHANISMS, run_hybrid_coassembly  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/coassembly_oleate_nanotube.json")
    ap.add_argument("--ode-mode", choices=["minimal", "full"], default=None, help="油酸 ODE 模式（默认读取配置：minimal）")
    ap.add_argument("--quick", action="store_true", help="快速模式：减少样本囊泡数用于快速校验")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "analysis" / "coassembly_mechanisms")
    args = ap.parse_args()

    cfg = json.loads((ROOT / args.config).read_text())
    if args.quick:
        cfg = copy.deepcopy(cfg)
        cfg["hybrid"]["n_vesicles"] = 200
        cfg["hybrid"]["n_bulk_boxes"] = 4

    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. 标准实验条件下（5 mM 油酸胶束 + 300 nM DNA tile）对比三种机制在 10min–4h 的演化
    time_rows: list[dict] = []
    mech_meta: dict[str, dict] = {}
    for mech in MECHANISMS:
        t_m = time.time()
        res = run_hybrid_coassembly(cfg, mechanism=mech, vesicle_ode_mode=args.ode_mode)
        elapsed = time.time() - t_m
        mech_meta[mech] = {
            "vesicle_ode_mode": res.vesicle_ode_mode,
            "overflow_count": res.overflow_count,
            "mean_events_per_vesicle": round(res.mean_events_per_vesicle, 2),
            "median_closure_time_min": round(float(pd.Series(res.t_close_s).median() / 60.0), 2),
            "elapsed_s": round(elapsed, 2),
        }
        for row in res.summary:
            time_rows.append({"mechanism": mech, **row})
        print(
            f"[{mech:14s}] 完成 ({elapsed:.1f}s) | 中位闭合时刻 = {mech_meta[mech]['median_closure_time_min']:.1f} min | "
            f"单囊泡平均随机事件 = {res.mean_events_per_vesicle:.1f} | 溢出 = {res.overflow_count}",
            flush=True,
        )

    df_time = pd.DataFrame(time_rows)
    df_time.to_csv(args.out / "time_series_comparison.csv", index=False)

    # 2. 动力学时间竞赛扫描：固定 300 nM DNA tile，改变胶束投加浓度 M0 ∈ {2.0, 5.0, 12.0} mM
    sweep_m0 = [2.0, 5.0, 12.0]
    sweep_rows: list[dict] = []
    for m0 in sweep_m0:
        for mech in ("M1_capture", "M2_encapsulate", "M3_concurrent"):
            t_sw = time.time()
            res = run_hybrid_coassembly(
                cfg,
                mechanism=mech,
                state_overrides={"env/micelle_lipid": m0},
                vesicle_ode_mode=args.ode_mode,
            )
            final = res.summary[-1]
            med_c = float(pd.Series(res.t_close_s).median() / 60.0)
            print(
                f"  [Sweep M0={m0:4.1f} mM | {mech:14s}] ({time.time() - t_sw:.1f}s) "
                f"中位闭合={med_c:5.1f} min | 240min 可见管阳性率={final['visible_tube_fraction']:.3f}",
                flush=True,
            )
            sweep_rows.append({
                "micelle_mM": m0,
                "mechanism": mech,
                "median_closure_min": med_c,
                **final,
            })

    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(args.out / "micelle_sweep_240min.csv", index=False)

    summary_payload = {
        "config": args.config,
        "mechanisms_meta": mech_meta,
        "time_series": time_rows,
        "micelle_sweep_240min": sweep_rows,
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    (args.out / "summary.json").write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2))

    cols = [
        "mechanism",
        "t_min",
        "born_fraction",
        "mean_diameter_um",
        "visible_tube_fraction",
        "vis_frac_1.0_1.8um",
        "vis_frac_1.8_2.8um",
        "vis_frac_2.8_10.0um",
        "mean_max_tube_um_given_vis",
        "superconcentrated_fraction_gt1p5x",
    ]
    print("\n=== 标准条件 (5 mM 油酸胶束 + 300 nM DNA tile) 时间序列判别特征 ===")
    print(df_time[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    sweep_cols = [
        "micelle_mM",
        "mechanism",
        "median_closure_min",
        "visible_tube_fraction",
        "mean_max_tube_um_given_vis",
        "superconcentrated_fraction_gt1p5x",
    ]
    print("\n=== 胶束浓度 M0 动力学时间竞赛扫描 (t = 240 min) ===")
    print(df_sweep[sweep_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n全部结果已保存至：{args.out}（总耗时 {time.time() - t0:.1f}s）")


if __name__ == "__main__":
    main()
