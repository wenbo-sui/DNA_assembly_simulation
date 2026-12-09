"""显微镜实验设计：模拟数据 → 各候选机制拟合 → AIC 选模型 → 混淆矩阵；Fisher 信息评估各时间点。

用法：
    poetry run python analysis/run_microscopy_design.py [--quick] [--shard I/N]
输出：output/analysis/microscopy_design/summary.json

断点续跑：每组 (视野数, 真值, 种子) 完成后立即写入 runs/<视野数>_<真值>_<种子>.json，
重新运行时跳过已完成的组。--shard I/N 只跑第 I 份（0 起），可在多台机器上并行；
把各机器的 runs/ 目录合并到一起，再不带 --shard 运行一次即可汇总（全部已完成，只算混淆矩阵与 Fisher 信息）。

参数值均为内部单位（k_inc: 1/(mM·s)，f_max: 1/s，field_volume: m³）。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.fit import Z_BOUND, Fitter  # noqa: E402
from analysis.problem import InferenceProblem  # noqa: E402
from analysis.synthetic import generate  # noqa: E402


def make_problem(base_cfg: dict, fit: list[str], fields_per_time: int) -> InferenceProblem:
    cfg = copy.deepcopy(base_cfg)
    cfg["fit"] = fit
    cfg["observations"]["microscopy"]["fields_per_time"] = fields_per_time
    return InferenceProblem(cfg)


def best_mle(prob, fitter, truth, extra, h1_best, h1_value):
    """多起点：共享参数取真值（或 H1 的最优解），额外参数取几个不同的值；对所有候选模型同样对待。

    设计研究回答“数据能否区分机制”，而不是“优化器能否从零找到最优”；真实数据需要另做全局搜索。
    """
    common = [n for n in prob.fit_names if n not in extra]
    bases = [{n: truth[n] for n in common}]
    if h1_best is not None:
        bases.append({n: h1_best[n] for n in common})
    def z_of(n, v):
        return prob.transforms[prob.fit_names.index(n)].to_z(v)

    starts = []
    for b in bases:
        z_common = {n: z_of(n, b[n]) for n in common}
        for z_extra in ([0.0] if not extra else [-1.5, 0.0, 3.0]):
            starts.append(np.array([z_common.get(n, z_extra) for n in prob.fit_names]))
    if h1_best is not None and extra:
        # 嵌套起点：H1 的最优解 + 额外参数取 H1 的值（φ = 0.5、ε = 0 在均匀先验的边界上，z 取 ±Z_BOUND）。
        # 保证嵌套模型的拟合不差于 H1，否则 AIC 比较会偏向 H1。
        z_common = {n: z_of(n, h1_best[n]) for n in common}
        z_nest = {}
        for n in extra:
            t = prob.transforms[prob.fit_names.index(n)]
            z_nest[n] = Z_BOUND if h1_value[n] >= float(t.to_theta(0.0)) else -Z_BOUND
        starts.append(np.array([z_common.get(n, z_nest.get(n)) for n in prob.fit_names]))
    best = None
    for z0 in starts:
        t0 = time.time()
        m = fitter.mle(z0)
        print(f"    起点 {np.round(z0, 2)} → NLL {m.objective:.3f}  评估 {m.n_eval} 次  {time.time() - t0:.0f}s  {m.message[:40]}",
              flush=True)
        if best is None or m.objective < best.objective:
            best = m
    return best


def fisher_by_time(prob: InferenceProblem, theta: dict[str, float], names: list[str], n_per_time: np.ndarray):
    """每个时间点对各参数（对数尺度）的期望 Fisher 信息：N · Σ_c (∂p_c/∂lnθ)² / p_c。中心差分。"""
    exp = prob.experiments[0]
    base = np.asarray(prob.predict(exp, theta)["microscopy"]["prob"])
    info = np.zeros((len(names), len(n_per_time)))
    for k, name in enumerate(names):
        h = 1e-3
        # φ = 0.5、ε = 0 处在边界上：用单侧差分、绝对步长
        if name == "fission_leak" and theta[name] == 0.0:
            plus = {**theta, name: 0.02}
            dp = (np.asarray(prob.predict(exp, plus)["microscopy"]["prob"]) - base) / 0.02
        elif name == "fission_asymmetry" and theta[name] >= 0.5:
            minus = {**theta, name: 0.48}
            dp = (base - np.asarray(prob.predict(exp, minus)["microscopy"]["prob"])) / 0.02
        else:
            up = {**theta, name: theta[name] * (1 + h)}
            dn = {**theta, name: theta[name] * (1 - h)}
            dp = (np.asarray(prob.predict(exp, up)["microscopy"]["prob"])
                  - np.asarray(prob.predict(exp, dn)["microscopy"]["prob"])) / (2 * h * theta[name])
            dp = dp * theta[name]  # 对 ln θ 求导
        info[k] = n_per_time * np.sum(dp**2 / np.clip(base, 1e-12, None), axis=-1)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/microscopy_design.json")
    ap.add_argument("--quick", action="store_true", help="只跑一个种子、一个样本量")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "analysis" / "microscopy_design")
    ap.add_argument("--shard", default="0/1", help="I/N：只跑任务列表中的第 I 份（共 N 份）")
    args = ap.parse_args()
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    if not 0 <= shard_i < shard_n:
        raise SystemExit(f"--shard {args.shard} 无效")
    runs_dir = args.out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    base = json.loads((ROOT / args.config).read_text())
    design = base["design"]
    sizes = design["fields_per_time"][:1] if args.quick else design["fields_per_time"]
    seeds = design["seeds"][:1] if args.quick else design["seeds"]
    hyps = base["hypotheses"]
    names = list(hyps)
    t_start = time.time()

    # 每个 (候选模型, 样本量) 只构建一次问题与拟合器（jit 编译只做一次）
    problems = {}
    for h in names:
        for f in sizes:
            problems[(h, f)] = make_problem(base, base["fit"] + hyps[h]["extra_fit"], f)
    fitters = {key: Fitter(p) for key, p in problems.items()}

    tasks = [(f, truth_h, seed) for f in sizes for truth_h in names for seed in seeds]
    mine = tasks[shard_i::shard_n]
    for f, truth_h, seed in mine:
        ckpt = runs_dir / f"{f}_{truth_h}_{seed}.json"
        if ckpt.exists():
            print(f"已完成，跳过：{ckpt.name}", flush=True)
            continue
        truth = {**problems[(truth_h, f)].default_theta(), **design["truth_common"], **hyps[truth_h]["truth"]}
        gen = make_problem(base, base["fit"], f)
        data = generate(gen, truth, seed)
        n_ves = int(data[data.observable == "microscopy/cells"].value.sum())
        result = {"fields_per_time": f, "truth": truth_h, "seed": seed, "n_vesicles": n_ves, "fits": {}}
        h1_best = None
        for h in names:  # H1 先拟合，其解作为 H2/H3 的起点之一
            prob, fitter = problems[(h, f)], fitters[(h, f)]
            prob.set_data(data)
            mle = best_mle(prob, fitter, truth, hyps[h]["extra_fit"], h1_best, hyps[names[0]]["truth"])
            if h == names[0]:
                h1_best = mle.theta
            k = len(prob.fit_names)
            result["fits"][h] = {"nll": mle.objective, "k": k, "aic": 2 * mle.objective + 2 * k,
                                 "theta": mle.theta}
        nll_h1 = result["fits"][names[0]]["nll"]
        bad = {h: round(result["fits"][h]["nll"] - nll_h1, 3) for h in names[1:]
               if result["fits"][h]["nll"] > nll_h1 + 0.1}
        if bad:  # 嵌套模型不应比 H1 差：说明优化没找到最优
            print(f"  警告：嵌套模型的 NLL 高于 H1 {bad}", flush=True)
        result["nesting_violation"] = bad
        aic = {h: result["fits"][h]["aic"] for h in names}
        best = min(aic, key=aic.get)
        d_aic = np.array([aic[h] - aic[best] for h in names])
        w = np.exp(-0.5 * d_aic) / np.exp(-0.5 * d_aic).sum()
        result["selected"] = best
        result["aic_weights"] = dict(zip(names, w.tolist()))
        tmp = ckpt.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        tmp.replace(ckpt)  # 原子写入：中途被杀不会留下半个文件
        est = result["fits"][truth_h]["theta"]
        extra = {p: round(est[p], 3) for p in hyps[truth_h]["extra_fit"]}
        print(f"视野/时间点={f:3d} 真值={truth_h:14s} seed={seed} 囊泡数={n_ves:5d} → 选中 {best:14s} "
              f"权重 {np.round(w, 3)} 估计 {extra}  [{time.time() - t_start:.0f}s]", flush=True)

    missing = [t for t in tasks if not (runs_dir / f"{t[0]}_{t[1]}_{t[2]}.json").exists()]
    if missing:
        print(f"本分片完成。还有 {len(missing)} 组未完成（其他分片或机器）；全部完成后不带 --shard 再运行一次以汇总。")
        return
    runs = [json.loads((runs_dir / f"{f}_{h}_{s}.json").read_text()) for f, h, s in tasks]

    # BIC：每个参数罚 ½·ln(测到的囊泡数)。似然对 ε 极敏感（多代分裂累积），20 视野时 AIC 会把 ε≈0.002 这种
    # 物理上无意义的泄漏判成 H3；BIC 的罚项（约 4.4 NLL/参数）能排除这种情况，而真实差异（ΔNLL ~ 10²–10³）不受影响。
    for r in runs:
        bic = {h: 2 * x["nll"] + x["k"] * np.log(r["n_vesicles"]) for h, x in r["fits"].items()}
        r["bic"] = bic
        r["selected_bic"] = min(bic, key=bic.get)

    # 混淆矩阵
    confusion = {}
    for crit, key in (("aic", "selected"), ("bic", "selected_bic")):
        confusion[crit] = {}
        for f in sizes:
            mat = {t: {h: 0 for h in names} for t in names}
            for r in runs:
                if r["fields_per_time"] == f:
                    mat[r["truth"]][r[key]] += 1
            confusion[crit][str(f)] = mat

    # 各时间点的 Fisher 信息（每时间点 10 个视野的期望囊泡数）
    fisher = {}
    times_min = (problems[(names[0], sizes[0])].obs_times["microscopy"] / 60).tolist()
    for truth_h in names:
        prob = make_problem(base, base["fit"], 10)
        truth = {**prob.default_theta(), **design["truth_common"], **hyps[truth_h]["truth"]}
        counts = np.asarray(prob.predict(prob.experiments[0], truth)["microscopy"]["count"]) * 10
        fnames = ["k_inc", "f_max", "nu_c", "fission_asymmetry", "fission_leak"]
        info = fisher_by_time(prob, {**truth, "nu_width": 0.05}, fnames, counts)
        fisher[truth_h] = {"times_min": times_min, "params": fnames, "info": info.tolist()}

    summary = {"runs": runs, "confusion": confusion, "fisher_by_time": fisher,
               "elapsed_s": time.time() - t_start}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    for crit in ("aic", "bic"):
        print(f"\n混淆矩阵（行：真实机制，列：{crit.upper()} 选中的机制）")
        for f, mat in confusion[crit].items():
            print(f"每时间点 {f} 个视野：")
            for t in names:
                print(f"  {t:14s} " + " ".join(f"{mat[t][h]:3d}" for h in names))
    print("\n各时间点 Fisher 信息（对数尺度参数；越大越有信息量），时间（min）：", times_min)
    for truth_h, fi in fisher.items():
        print(f"真值 {truth_h}:")
        for name, row in zip(fi["params"], fi["info"]):
            print(f"  {name:18s} " + " ".join(f"{v:9.3g}" for v in row))
    print(f"\n总耗时 {time.time() - t_start:.0f}s，输出 {args.out}")


if __name__ == "__main__":
    main()
