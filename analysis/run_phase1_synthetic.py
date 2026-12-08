"""第一阶段推断流程（模拟数据）：生成数据 → MAP → MLE → 留出预测 → Laplace → profile likelihood。

用法：
    poetry run python analysis/run_phase1_synthetic.py [--config configs/phase1_synthetic_fit.json]
输出：output/analysis/phase1_synthetic/{data.csv, summary.json}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.fit import Fitter, classify_profile  # noqa: E402
from analysis.problem import InferenceProblem  # noqa: E402
from analysis.synthetic import generate  # noqa: E402
from core.units import to_internal  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1_synthetic_fit.json")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "analysis" / "phase1_synthetic")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    prob = InferenceProblem(args.config)
    units = prob.experiments[0].model.param_units
    syn = prob.config["synthetic"]
    truth = {**prob.default_theta(),
             **{k: to_internal(v["value"], v["unit"], units[k], k) for k, v in syn["truth"].items()}}
    data = generate(prob, truth, syn["seed"])
    data.to_csv(args.out / "data.csv", index=False)
    prob.set_data(data)
    print(f"数据：{len(data)} 个观测点（拟合 {prob.n_observations('fit')}，留出 {prob.n_observations('holdout')}）")

    fitter = Fitter(prob)
    t0 = time.time()
    m = fitter.map()
    print(f"MAP：{m.message}，{m.n_eval} 次求值，{time.time() - t0:.1f}s")
    mle = fitter.mle(m.z)
    print(f"MLE：{mle.message}，{mle.n_eval} 次求值")
    nll_truth = -float(prob.loglik({k: jnp.asarray(v) for k, v in truth.items()}))
    print(f"负对数似然：MLE {mle.objective:.2f}，真值 {nll_truth:.2f}（MLE 应 ≤ 真值）")

    # 留出实验：以 MLE 参数预测，计算标准化残差（噪声模型下应约为 1）
    holdout = {}
    for exp in prob.experiments:
        if exp.role != "holdout":
            continue
        pred = prob.predict(exp, mle.theta)
        for name, spec in prob.observables.items():
            d = data[(data.experiment == exp.id) & (data.observable == name)].value.to_numpy()
            p = np.asarray(pred[name])
            nz = spec["noise"]
            if nz["model"] == "proportional_gaussian":
                r = (d - p) / (nz["rel_sigma"] * np.abs(p) + nz["floor"])
            else:
                r = np.log(d / p) / nz["sigma_log"]
            holdout[f"{exp.id}/{name}"] = float(np.sqrt(np.mean(r**2)))

    lap = fitter.laplace(m.z)
    width = prob.config["profile"]["max_half_width_z"]
    n_pts = prob.config["profile"]["n_points"]
    profiles, ident = {}, {}
    for i, t in enumerate(prob.transforms):
        half = float(np.clip(4.0 * lap["sd_z"][i], 0.3, width))
        offsets = np.linspace(-half, half, n_pts)
        t0 = time.time()
        prof = fitter.profile(mle, i, offsets)
        profiles[t.name] = {"theta": prof["theta"].tolist(), "delta": prof["delta"].tolist()}
        ident[t.name] = classify_profile(t.name, prof)
        print(f"profile {t.name}: {time.time() - t0:.1f}s")

    rows = []
    for i, t in enumerate(prob.transforms):
        idf = ident[t.name]
        rows.append({
            "param": t.name,
            "unit": units[t.name],
            "truth": truth[t.name],
            "map": m.theta[t.name],
            "mle": mle.theta[t.name],
            "laplace_sd_z": float(lap["sd_z"][i]),
            "status": idf.status,
            "ci95_low": idf.ci_low,
            "ci95_high": idf.ci_high,
            "notes": idf.notes,
        })
    summary = {
        "config": args.config,
        "n_obs_fit": prob.n_observations("fit"),
        "nll_mle": mle.objective,
        "nll_truth": nll_truth,
        "holdout_rms_standardized_residual": holdout,
        "hessian_eigvals": lap["eigvals"].tolist(),
        "hessian_eigvecs": lap["eigvecs"].tolist(),
        "params": rows,
        "profiles": profiles,
        "fit_names": prob.fit_names,
        "elapsed_s": time.time() - t_start,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    print("\n参数           真值          MLE           95% CI（profile）               状态")
    for r in rows:
        ci = f"[{r['ci95_low']:.4g}, {r['ci95_high']:.4g}]" if r["status"] == "identifiable" else \
             f"[{r['ci95_low'] if r['ci95_low'] is None else format(r['ci95_low'], '.4g')}, " \
             f"{r['ci95_high'] if r['ci95_high'] is None else format(r['ci95_high'], '.4g')}]"
        print(f"{r['param']:13s} {r['truth']:<13.4g} {r['mle']:<13.4g} {ci:31s} {r['status']}")
    print("\n留出实验标准化残差 RMS（≈1 表示在噪声范围内）：")
    for k, v in holdout.items():
        print(f"  {k}: {v:.2f}")
    print(f"\nHessian 特征值（z 空间）：{np.array2string(lap['eigvals'], precision=3)}")
    print(f"总耗时 {time.time() - t_start:.0f}s，输出 {args.out}")


if __name__ == "__main__":
    main()
