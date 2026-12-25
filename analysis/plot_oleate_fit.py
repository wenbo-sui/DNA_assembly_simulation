"""绘制油酸囊泡时间序列显微统计与多机理 ODE 拟合对比图。

输出至 output/oleate_microscopy_fit/：
  - <exp_id>_model_comparison.png  : 单视野囊泡数(t)、检测囊泡均径/中位径(t) 与 6 个候选 ODE 拟合轨迹对比
  - <exp_id>_size_distributions.png: 各时间点实测粒径分布直方图 vs 最优 ODE 模型预测分布
  - <exp_id>_profiles.png          : 一维 Profile Likelihood Δ(2·ΔNLL) 与 95% χ²₁ 阈值曲线

用法：
    /Users/tianlimin/anaconda3/bin/python analysis/plot_oleate_fit.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

MODEL_LABELS = {
    "M1_de_novo_no_fusion": "M1: 3-state De Novo (no fusion/loss)",
    "M2_de_novo_smoluchowski": "M2: 3-state De Novo + Smoluchowski Fusion",
    "M3_full_6state_de_novo": "M3: Full 6-state De Novo + Disc Closure + Fusion",
    "M4_de_novo_size_selective_agg": "M4: 3-state De Novo + Size-Selective Loss (∝D²)",
    "M5_de_novo_fusion_and_agg": "M5: 3-state De Novo + Fusion + Size-Selective Loss",
    "M6_preformed_growth_fission": "M6: Pre-formed Growth + Binary Fission",
}
MODEL_COLORS = {
    "M1_de_novo_no_fusion": "#e67e22",
    "M2_de_novo_smoluchowski": "#1f77b4",
    "M3_full_6state_de_novo": "#2ca02c",
    "M4_de_novo_size_selective_agg": "#8e44ad",
    "M5_de_novo_fusion_and_agg": "#00897b",
    "M6_preformed_growth_fission": "#d62728",
}
MODEL_STYLES = {
    "M1_de_novo_no_fusion": "--",
    "M2_de_novo_smoluchowski": "-.",
    "M3_full_6state_de_novo": ":",
    "M4_de_novo_size_selective_agg": "-",
    "M5_de_novo_fusion_and_agg": "--",
    "M6_preformed_growth_fission": ":",
}


def plot_dataset_fit(exp_id: str, summary: dict, processed_dir: Path, out_dir: Path) -> None:
    models_info = summary["models"]
    best_m = summary["selected_bic"]

    # Load field & vesicle raw tables for individual field scatter & IQR error bars
    if exp_id == "oleate_20260923":
        ves_df = pd.read_csv(processed_dir / "oleate_20260923_vesicles.csv")
        fld_df = pd.read_csv(processed_dir / "oleate_20260923_fields.csv")
    else:
        ves_df = pd.read_csv(processed_dir / "oleate_20261214_tf_vesicles.csv")
        fld_df = pd.read_csv(processed_dir / "oleate_20261214_tf_fields.csv")
        max_t = max(summary["times_h"]) * 3600.0 + 1.0
        ves_df = ves_df[ves_df.t_s <= max_t]
        fld_df = fld_df[fld_df.t_s <= max_t]

    pts_best = pd.read_csv(out_dir / f"{exp_id}_{best_m}_timepoints.csv")
    hist_best = pd.read_csv(out_dir / f"{exp_id}_{best_m}_histograms.csv")
    d_min_win = float(hist_best["d_low_um"].min())
    d_max_win = float(hist_best["d_high_um"].max())

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=180)
    ax_c, ax_d = axes

    # Individual field counts scatter (strictly aligned with configured measurement window)
    v_win = ves_df[(ves_df.diameter_um >= d_min_win) & (ves_df.diameter_um < d_max_win)]
    per_fld = v_win.groupby(["t_s", "field"]).size()
    fld_t_h, fld_cnt = [], []
    for _, row in fld_df.iterrows():
        fld_t_h.append(row["t_s"] / 3600.0)
        fld_cnt.append(int(per_fld.get((row["t_s"], row["field"]), 0)))
    ax_c.scatter(fld_t_h, fld_cnt, color="#7f8c8d", alpha=0.45, s=32, zorder=2, label="Observed single-field counts")
    ax_c.plot(
        pts_best["t_h"],
        pts_best["obs_count_mean"],
        "ko",
        markersize=6.5,
        zorder=5,
        label="Observed mean count / field",
    )

    # Observed diameter mean + IQR
    t_nonempty, d_mean, d_med, d_q1, d_q3 = [], [], [], [], []
    for t_s in sorted(fld_df["t_s"].unique()):
        vg = v_win[np.isclose(v_win.t_s, t_s)]["diameter_um"].to_numpy()
        if len(vg) > 0:
            t_nonempty.append(t_s / 3600.0)
            d_mean.append(np.mean(vg))
            d_med.append(np.median(vg))
            d_q1.append(np.percentile(vg, 25))
            d_q3.append(np.percentile(vg, 75))
    if t_nonempty:
        t_arr = np.array(t_nonempty)
        q1_arr, q3_arr, med_arr, mean_arr = np.array(d_q1), np.array(d_q3), np.array(d_med), np.array(d_mean)
        ax_d.vlines(t_arr, q1_arr, q3_arr, color="#555555", linewidth=2.5, alpha=0.65, label="Observed IQR (Q1–Q3)")
        ax_d.scatter(t_arr, med_arr, color="#444444", marker="s", s=34, zorder=4, label="Observed median diameter")
        ax_d.scatter(t_arr, mean_arr, color="black", marker="D", s=44, zorder=5, label="Observed mean diameter")

    # Model trajectories
    for m_name in MODEL_LABELS:
        if m_name not in models_info:
            continue
        traj_path = out_dir / f"{exp_id}_{m_name}_trajectory.csv"
        if not traj_path.exists():
            continue
        traj = pd.read_csv(traj_path)
        info = models_info[m_name]
        lbl = f"{MODEL_LABELS[m_name]} (ΔBIC={info['delta_bic']:.1f})"
        lw = 2.4 if m_name == best_m else 1.7
        ax_c.plot(
            traj["t_h"],
            traj["pred_count_per_field"],
            linestyle=MODEL_STYLES[m_name],
            color=MODEL_COLORS[m_name],
            linewidth=lw,
            label=lbl,
        )
        ax_d.plot(
            traj["t_h"],
            traj["pred_mean_diameter_um"],
            linestyle=MODEL_STYLES[m_name],
            color=MODEL_COLORS[m_name],
            linewidth=lw,
            label=MODEL_LABELS[m_name].split(":")[0],
        )

    ax_c.set_xlabel("Time (h)", fontsize=11)
    ax_c.set_ylabel("Detected vesicles per field", fontsize=11)
    ax_c.set_title(f"{exp_id}: Vesicle Number Evolution & ODE Fits", fontsize=12, fontweight="bold")
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(fontsize=8.2, loc="best")

    ax_d.set_xlabel("Time (h)", fontsize=11)
    ax_d.set_ylabel("Detected vesicle diameter (µm)", fontsize=11)
    ax_d.set_title(f"{exp_id}: Vesicle Size Evolution & ODE Fits", fontsize=12, fontweight="bold")
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(fontsize=8.5, loc="best")

    fig.tight_layout()
    fig.savefig(out_dir / f"{exp_id}_model_comparison.png")
    plt.close(fig)

    # 2. Size histogram comparison at each non-empty time point for best BIC model
    hist_df = pd.read_csv(out_dir / f"{exp_id}_{best_m}_histograms.csv")
    valid_times = [
        t_h
        for t_h, grp in hist_df.groupby("t_h")
        if grp["obs_count"].sum() > 0
    ]
    if valid_times:
        ncols = min(3, len(valid_times))
        nrows = (len(valid_times) + ncols - 1) // ncols
        fig2, axes2 = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.6 * nrows), dpi=170, squeeze=False)
        for idx, t_h in enumerate(valid_times):
            ax = axes2[idx // ncols][idx % ncols]
            sub = hist_df[np.isclose(hist_df.t_h, t_h)].sort_values("bin_index")
            widths = sub["d_high_um"].to_numpy() - sub["d_low_um"].to_numpy()
            n_tot = int(sub["obs_count"].sum())
            ax.bar(
                sub["d_low_um"],
                sub["obs_prob"],
                width=widths,
                align="edge",
                color="#95a5a6",
                edgecolor="#2c3e50",
                alpha=0.65,
                label=f"Observed (n={n_tot})",
            )
            ax.plot(
                sub["d_center_um"],
                sub["pred_prob"],
                "-o",
                color=MODEL_COLORS.get(best_m, "#1f77b4"),
                linewidth=2.0,
                markersize=4,
                label=f"{best_m.split('_')[0]} fit",
            )
            ax.set_xscale("log")
            ax.set_xlabel("Diameter (µm)")
            ax.set_ylabel("Bin probability")
            ax.set_title(f"t = {t_h:g} h (n = {n_tot})", fontsize=10.5, fontweight="bold")
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)
        for idx in range(len(valid_times), nrows * ncols):
            axes2[idx // ncols][idx % ncols].axis("off")
        fig2.suptitle(f"{exp_id}: Single-Vesicle Size Distributions vs {best_m} Fit", fontsize=12.5, fontweight="bold")
        fig2.tight_layout()
        fig2.savefig(out_dir / f"{exp_id}_size_distributions.png")
        plt.close(fig2)

    # 3. Profile likelihood curves
    profs = summary.get("profiles", {})
    ident_map = {row["param"]: row for row in summary.get("identifiability", [])}
    if profs:
        p_names = list(profs.keys())
        ncols = min(4, len(p_names))
        nrows = (len(p_names) + ncols - 1) // ncols
        fig3, axes3 = plt.subplots(nrows, ncols, figsize=(3.7 * ncols, 3.2 * nrows), dpi=170, squeeze=False)
        for idx, pn in enumerate(p_names):
            ax = axes3[idx // ncols][idx % ncols]
            th = np.asarray(profs[pn]["theta"])
            dl = np.asarray(profs[pn]["delta"])
            order = np.argsort(th)
            th, dl = th[order], dl[order]
            ax.plot(th, dl, "-o", color="#1f77b4", markersize=3.5, linewidth=1.8)
            ax.axhline(3.84146, color="#e74c3c", linestyle="--", linewidth=1.2, label="95% CI (χ²₁=3.84)")
            id_row = ident_map.get(pn, {})
            for bound_key in ("ci95_low", "ci95_high"):
                b_val = id_row.get(bound_key)
                if b_val is not None and np.isfinite(b_val):
                    ax.axvline(float(b_val), color="#e74c3c", linestyle=":", linewidth=1.0, alpha=0.8)
            unit_str = id_row.get("internal_unit", "")
            is_log_param = np.all(th > 0) and (
                (th.max() / max(th.min(), 1e-30) > 3.0)
                or (unit_str not in ("", "dimensionless", "um"))
            )
            if is_log_param:
                ax.set_xscale("log")
            title_lbl = f"{pn} ({unit_str})" if unit_str and unit_str != "dimensionless" else pn
            ax.set_title(title_lbl, fontsize=9.8, fontweight="bold")
            ax.set_ylabel("2·ΔNLL")
            ax.set_ylim(bottom=-0.3, top=max(8.0, min(float(np.nanmax(dl)) * 1.08, 25.0)))
            ax.grid(True, alpha=0.25)
            if idx == 0:
                ax.legend(fontsize=7.5)
        for idx in range(len(p_names), nrows * ncols):
            axes3[idx // ncols][idx % ncols].axis("off")
        fig3.suptitle(f"{exp_id}: Profile Likelihoods ({summary.get('profile_target_model', '')})", fontsize=12, fontweight="bold")
        fig3.tight_layout()
        fig3.savefig(out_dir / f"{exp_id}_profiles.png")
        plt.close(fig3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "oleate_microscopy_fit")
    args = ap.parse_args()

    summary_path = args.out / "fit_summary.json"
    all_summaries = json.loads(summary_path.read_text())
    for exp_id, summary in all_summaries.items():
        plot_dataset_fit(exp_id, summary, args.processed, args.out)
        print(f"已生成图表：{exp_id}")


if __name__ == "__main__":
    main()
