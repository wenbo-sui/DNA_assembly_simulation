"""油酸囊泡 ODE + DNA 纳米管变体积 Gillespie 混合模拟编排引擎（不修改 core/）。

将两类成熟方法在原细胞并发自组装场景中耦合：
- 油酸囊泡（高拷贝连续态）：Blöchliger–Rasi–Mavelli–Szostak 自发成囊与膜生长/渗透体积 ODE；
- DNA 纳米管（飞升腔内低拷贝离散态）：Carletti & Filisetti (2012) 动态变体积 Gillespie 随机模拟 +
  Mardanlou, Franco & Schulman (2018, 2020) 纳米管成核-可逆延伸-端对端连接动力学 +
  Giddings (1968) 刚性杆闭合捕获空间排斥统计力学。

支持三种候选机制的平行对照：
- M1_capture:     体相先经 Gillespie 成核生长出纳米管 → 囊泡闭合瞬间按刚性杆空间排斥捕获 → 腔内变体积弛豫；
- M2_encapsulate: 囊泡闭合瞬间先包封 DNA tile 单体 → 在动态变体积囊泡腔内经 Gillespie 随机成核与生长；
- M3_concurrent:  体相组装捕获与腔内变体积成核生长同时开启的广义并发竞争模型。
"""

from __future__ import annotations

from functools import partial
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from core.fused import solve
from core.params import ParamRegistry
from core.units import to_internal
from observables.coassembly_fluorescence import summarize_by_time_and_size, vesicle_coassembly_metrics
from plugins.dna_nanotube.gillespie import simulate_variable_volume_gillespie
from plugins.dna_nanotube.physics import OMEGA_MM_PER_UM3, rigid_rod_capture_factor, tiles_to_length_um
from plugins.dna_nanotube.process import BulkNanotubeMoment
from plugins.membrane import physics as mem_physics
from plugins.membrane.process import DeNovoVesiculation, MinimalDeNovoVesiculation

MECHANISMS = ("M1_capture", "M2_encapsulate", "M3_concurrent")
VESICLE_ODE_MODES = ("minimal", "full")

MINIMAL_REQUIRED_PARAMS = {
    # 精简版 3 变量油酸自发成囊、膜生长与等渗融合参数（默认）
    "cac": "mM",
    "k_nuc_v": "1/s",
    "n_nuc_v": "dimensionless",
    "k_mat": "1/(mM*s)",
    "k_inc": "1/(mM*s)",
    "k_fuse": "1/(pM*s)",
    "a_lipid": "um**2",
    "d0_ves": "um",
    "sigma_ln_d0": "dimensionless",
    # DNA 纳米管成核与生长参数
    "k_nuc_dna": "1/s",
    "n_nuc_dna": "dimensionless",
    "k_elong": "1/(mM*s)",
    "c_crit_dna": "mM",
    "k_join": "1/(mM*s)",
    "tile_length": "um",
    "tiles_per_ring": "dimensionless",
    # 捕获/包封与显微镜观测参数
    "xi_mono": "dimensionless",
    "xi_tube": "dimensionless",
    "det_d_min": "um",
    "det_d_width": "um",
    "min_visible_tube": "um",
}

FULL_EXTRA_PARAMS = {
    # 完整 6 变量版（含开放双层圆盘中间态 + Kedem–Katchalsky 渗透 + Fick 跨膜扩散）额外参数
    "k_close": "1/s",
    "P_f": "um/s",
    "P_s": "um/s",
    "v_w": "m**3/mol",
    "c_out": "mM",
}

REQUIRED_PARAMS = {**MINIMAL_REQUIRED_PARAMS, **FULL_EXTRA_PARAMS}


@dataclass
class HybridResult:
    """单次混合 ODE–Gillespie 模拟的完整输出。"""

    mechanism: str
    save_ts_s: np.ndarray
    bulk_ode: dict[str, np.ndarray]
    t_close_s: np.ndarray
    d0_um: np.ndarray
    metrics: dict[str, np.ndarray]
    summary: list[dict[str, float]]
    overflow_count: int
    mean_events_per_vesicle: float
    vesicle_ode_mode: str = "minimal"


def _load_cfg(config: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(config, dict):
        return config
    return json.loads(Path(config).read_text())


def solve_macroscopic_ode(
    params: dict[str, float],
    m0_mM: float,
    dna0_mM: float,
    t_end_s: float,
    n_ode_points: int = 401,
    seed_vesicle_lipid_mM: float = 0.0,
    vesicle_ode_mode: str = "minimal",
) -> dict[str, np.ndarray]:
    """用 core.fused.solve (diffrax Kvaerno5) 求解宏观油酸自发成囊 ODE 与体相纳米管矩 ODE。

    vesicle_ode_mode:
        - "minimal"（默认）：3 变量精简油酸 ODE (MinimalDeNovoVesiculation: M, L_ves, C_ves)；
        - "full"：6 变量完整油酸 ODE (DeNovoVesiculation: 含圆盘中间态 B 及渗透/溶质扩散项)。
    """
    if vesicle_ode_mode not in VESICLE_ODE_MODES:
        raise ValueError(f"未知 vesicle_ode_mode {vesicle_ode_mode!r}，可选 {VESICLE_ODE_MODES}")

    a0_each = np.pi * params["d0_ves"] ** 2
    v0_each = (np.pi / 6.0) * params["d0_ves"] ** 3
    lipids_per_ves = a0_each / params["a_lipid"]
    conc_pM0 = 1e9 * seed_vesicle_lipid_mM / lipids_per_ves if lipids_per_ves > 0 else 0.0

    if vesicle_ode_mode == "minimal":
        procs = [MinimalDeNovoVesiculation(), BulkNanotubeMoment()]
        y0 = {
            "env/micelle_lipid": m0_mM,
            "ves/membrane_lipid": seed_vesicle_lipid_mM,
            "ves/conc": conc_pM0,
            "dna/monomer": dna0_mM * 1e6,  # mM -> nM
            "dna/tube_conc": 0.0,
            "dna/polymer_tile": 0.0,
        }
    else:
        procs = [DeNovoVesiculation(), BulkNanotubeMoment()]
        n_ves0 = conc_pM0 * 1e-9 * mem_physics.N_A
        vol_frac0 = (n_ves0 * v0_each) / 1e15  # mL/L
        y0 = {
            "env/micelle_lipid": m0_mM,
            "env/bilayer_lipid": 0.0,
            "ves/membrane_lipid": seed_vesicle_lipid_mM,
            "ves/conc": conc_pM0,
            "ves/volume_frac": vol_frac0,
            "ves/solute_total": vol_frac0 * params["c_out"],
            "dna/monomer": dna0_mM * 1e6,  # mM -> nM
            "dna/tube_conc": 0.0,
            "dna/polymer_tile": 0.0,
        }
    # BulkNanotubeMoment 的内部浓度单位为 nM，而 hybrid.REQUIRED_PARAMS 为 mM：精确换算对应参数
    p_macro = dict(params)
    p_macro["c_crit_dna"] = params["c_crit_dna"] * 1e6  # mM -> nM
    p_macro["k_elong"] = params["k_elong"] * 1e-6       # 1/(mM*s) -> 1/(nM*s)
    p_macro["k_join"] = params["k_join"] * 1e-6         # 1/(mM*s) -> 1/(nM*s)

    p_jax = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in p_macro.items()}
    ts = jnp.linspace(0.0, t_end_s, n_ode_points)
    ys = solve(procs, y0, p_jax, ts, rtol=1e-9, atol=1e-12, method="Kvaerno5")
    out = {"t": np.asarray(ts)}
    out.update({k: np.asarray(v) for k, v in ys.items()})
    for proc in procs:
        for dk, dv in proc.derived(ys, p_jax).items():
            out[dk] = np.asarray(dv)
    return out


@partial(jax.jit, static_argnames=("n_ves_grid",))
def _batched_vesicle_trajectories(
    t_close_arr: Array,
    d0_arr: Array,
    ts_macro: Array,
    phi_inc_macro: Array,
    psi_fuse_macro: Array,
    save_ts: Array,
    n_ves_grid: int = 81,
) -> tuple[Array, Array, Array, Array]:
    """模块级编译的单囊泡面积-体积轨迹批量计算器（纯精确解析积分）。

    在 TANa（含 ~100 mM 不透膜 NaCl）等渗条件下，单囊泡在 [t_close, t] 上的演化由两项已发表机制精确积分给出：
    1. 胶束慢相膜并入（Chen & Szostak, Biophys. J. 2004）：Φ_inc(t) = ∫_0^t k_inc · M_eff(s) ds；
    2. Smoluchowski 等渗双分子囊泡融合（Nir, Bentz & Wilschut, Biochemistry 1980; Cheng & Luisi, JPCB 2003）：
       Ψ_fuse(t) = ∫_0^t k_fuse · C_ves(s) ds；
       V_i(t) = V_{i,0} · exp(Ψ_fuse(t) − Ψ_fuse(t_close))，
       A_i(t) = A_{i,0} · exp(Φ_inc(t) − Φ_inc(t_close) + Ψ_fuse(t) − Ψ_fuse(t_close))。
    严格保持 c_in == c_out 等渗平衡，且 ν_i(t) = exp(−1.5 ΔΦ_inc − 0.5 ΔΨ_fuse) ≤ 1 恒成立。
    """
    t_end = ts_macro[-1]

    def single(t_close, d0):
        t_start = jnp.minimum(t_close, t_end - 1e-6)
        ts_grid = jnp.linspace(t_start, t_end, n_ves_grid)
        phi0 = jnp.interp(t_start, ts_macro, phi_inc_macro)
        psi0 = jnp.interp(t_start, ts_macro, psi_fuse_macro)
        a0 = jnp.pi * d0**2
        v0 = (jnp.pi / 6.0) * d0**3

        d_phi = jnp.interp(ts_grid, ts_macro, phi_inc_macro) - phi0
        d_psi = jnp.interp(ts_grid, ts_macro, psi_fuse_macro) - psi0
        vol_grid = v0 * jnp.exp(d_psi)
        area_grid = a0 * jnp.exp(d_phi + d_psi)

        area_save = jnp.interp(save_ts, ts_grid, area_grid)
        vol_save = jnp.interp(save_ts, ts_grid, vol_grid)
        return ts_grid, vol_grid, area_save, vol_save

    return jax.vmap(single)(t_close_arr, d0_arr)


@partial(jax.jit, static_argnames=("max_events",))
def _batched_variable_volume_ssa(
    keys: Array,
    ts_grids: Array,
    vol_grids: Array,
    mon0: Array,
    tubes0: Array,
    seg_inflows: Array,
    save_ts: Array,
    k_nuc: Array,
    n_nuc: Array,
    k_elong: Array,
    c_crit: Array,
    k_join: Array,
    allow_nuc: Array,
    max_events: int = 120_000,
) -> dict[str, Array]:
    """模块级编译的批量变体积 Gillespie 内核（跨多次运行复用 XLA 编译缓存）。"""
    return jax.vmap(
        lambda rk, tg, vg, m_i, tb_i, inf_i: simulate_variable_volume_gillespie(
            rk, tg, vg, m_i, tb_i, save_ts, k_nuc, n_nuc, k_elong, c_crit, k_join, allow_nuc,
            seg_monomer_inflow=inf_i,
            max_events=max_events,
        )
    )(keys, ts_grids, vol_grids, mon0, tubes0, seg_inflows)


def sample_vesicle_cohorts(
    rng: np.random.Generator,
    bulk_ode: dict[str, np.ndarray],
    params: dict[str, float],
    save_ts_s: np.ndarray,
    n_vesicles: int,
    n_ves_grid: int = 81,
) -> tuple[np.ndarray, np.ndarray, Array, Array, Array, Array]:
    """按闭合通量 J_close(t) 抽样新生囊泡诞生时刻与初始多分散粒径，并批量求解单囊泡变体积轨迹。"""
    ts = bulk_ode["t"]
    flux = np.clip(bulk_ode["ves/closure_flux"], 0.0, None)
    dt = np.diff(ts)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (flux[:-1] + flux[1:]) * dt)])
    if cum[-1] <= 1e-30:
        t_close = np.zeros((n_vesicles,), dtype=np.float64)
    else:
        cdf = cum / cum[-1]
        u = rng.uniform(0.0, 1.0, size=n_vesicles)
        t_close = np.interp(u, cdf, ts)

    d0 = params["d0_ves"] * np.exp(rng.normal(0.0, params["sigma_ln_d0"], size=n_vesicles))

    m_eff = np.clip(bulk_ode["env/micelle_lipid"] - params["cac"], 0.0, None)
    phi_inc = np.concatenate(
        [[0.0], np.cumsum(0.5 * (m_eff[:-1] + m_eff[1:]) * dt)]
    ) * params["k_inc"]

    c_ves_pM = np.clip(bulk_ode["ves/conc"], 0.0, None)
    psi_fuse = np.concatenate(
        [[0.0], np.cumsum(0.5 * (c_ves_pM[:-1] + c_ves_pM[1:]) * dt)]
    ) * params["k_fuse"]

    ts_ves, vol_ves, area_save, vol_save = _batched_vesicle_trajectories(
        jnp.asarray(t_close, dtype=jnp.float64),
        jnp.asarray(d0, dtype=jnp.float64),
        jnp.asarray(ts, dtype=jnp.float64),
        jnp.asarray(phi_inc, dtype=jnp.float64),
        jnp.asarray(psi_fuse, dtype=jnp.float64),
        jnp.asarray(save_ts_s, dtype=jnp.float64),
        n_ves_grid=n_ves_grid,
    )
    return t_close, d0, ts_ves, vol_ves, area_save, vol_save


def simulate_bulk_solution_gillespie(
    key: Array,
    params: dict[str, float],
    dna0_mM: float,
    t_end_s: float,
    n_boxes: int = 16,
    box_volume_um3: float = 60.0,
    n_bulk_snapshots: int = 81,
    max_bulk_tubes: int = 256,
) -> dict[str, np.ndarray]:
    """用 Gillespie 算法模拟体相介观控制体积池中的 DNA 纳米管成核、延伸与端对端连接。"""
    ts_bulk = jnp.linspace(0.0, t_end_s, n_bulk_snapshots)
    ts_boxes = jnp.broadcast_to(ts_bulk, (n_boxes, n_bulk_snapshots))
    vol_boxes = jnp.full((n_boxes, n_bulk_snapshots), box_volume_um3, dtype=jnp.float64)
    mean_mon0 = dna0_mM * OMEGA_MM_PER_UM3 * box_volume_um3

    k_init, k_run = jax.random.split(key)
    mon0_boxes = jax.random.poisson(k_init, lam=mean_mon0, shape=(n_boxes,)).astype(jnp.int64)
    tubes0_boxes = jnp.zeros((n_boxes, max_bulk_tubes), dtype=jnp.int64)
    zero_inflows = jnp.zeros((n_boxes, n_bulk_snapshots - 1), dtype=jnp.int64)
    keys = jax.random.split(k_run, n_boxes)

    res = _batched_variable_volume_ssa(
        keys,
        ts_boxes,
        vol_boxes,
        mon0_boxes,
        tubes0_boxes,
        zero_inflows,
        ts_bulk,
        jnp.float64(params["k_nuc_dna"]),
        jnp.float64(params["n_nuc_dna"]),
        jnp.float64(params["k_elong"]),
        jnp.float64(params["c_crit_dna"]),
        jnp.float64(params["k_join"]),
        jnp.float64(1.0),
        max_events=300_000,
    )
    # 合并 n_boxes 个独立体相控制盒为总体积 V_pool = n_boxes · box_volume_um3 的纳米管池
    mon_sum = np.asarray(jnp.sum(res["monomers"], axis=0))  # [S_bulk]
    tubes_pool = np.asarray(jnp.transpose(res["tubes"], (1, 0, 2)).reshape(n_bulk_snapshots, -1))
    v_pool = n_boxes * box_volume_um3
    c1_bulk_mM = mon_sum / (OMEGA_MM_PER_UM3 * v_pool)
    return {
        "ts_bulk": np.asarray(ts_bulk),
        "v_pool_um3": v_pool,
        "c1_bulk_mM": c1_bulk_mM,
        "tubes_pool": tubes_pool,
        "overflow": bool(np.any(np.asarray(res["overflow"]))),
    }


def _prepare_closure_initial_states(
    rng: np.random.Generator,
    mechanism: str,
    t_close_s: np.ndarray,
    d0_um: np.ndarray,
    dna0_mM: float,
    params: dict[str, float],
    bulk_pool: dict[str, np.ndarray] | None,
    max_ves_tubes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """生成每个囊泡在闭合时刻 t_close 的腔内初始离散状态 (monomers0, tubes0)。"""
    n_ves = t_close_s.shape[0]
    v0_um3 = (np.pi / 6.0) * d0_um**3
    mon0 = np.zeros((n_ves,), dtype=np.int64)
    tubes0 = np.zeros((n_ves, max_ves_tubes), dtype=np.int64)

    if mechanism == "M2_encapsulate":
        lam_mono = params["xi_mono"] * dna0_mM * OMEGA_MM_PER_UM3 * v0_um3
        mon0 = rng.poisson(np.clip(lam_mono, 0.0, None)).astype(np.int64)
        return mon0, tubes0

    assert bulk_pool is not None
    ts_b = bulk_pool["ts_bulk"]
    v_pool = float(bulk_pool["v_pool_um3"])
    c1_at_close = np.interp(t_close_s, ts_b, bulk_pool["c1_bulk_mM"])
    lam_mono = params["xi_mono"] * c1_at_close * OMEGA_MM_PER_UM3 * v0_um3
    mon0 = rng.poisson(np.clip(lam_mono, 0.0, None)).astype(np.int64)

    for i in range(n_ves):
        b_idx = int(np.argmin(np.abs(ts_b - t_close_s[i])))
        active_tiles = bulk_pool["tubes_pool"][b_idx]
        active_tiles = active_tiles[active_tiles > 0]
        if active_tiles.size == 0:
            continue
        lengths_um = active_tiles * params["tile_length"] / params["tiles_per_ring"]
        k_rod = np.asarray(rigid_rod_capture_factor(jnp.asarray(lengths_um), jnp.asarray(d0_um[i])))
        p_cap = np.clip(params["xi_tube"] * (v0_um3[i] / v_pool) * k_rod, 0.0, 1.0)
        captured = active_tiles[rng.uniform(0.0, 1.0, size=active_tiles.size) < p_cap]
        n_keep = min(captured.size, max_ves_tubes)
        if n_keep > 0:
            tubes0[i, :n_keep] = captured[:n_keep]
    return mon0, tubes0


def run_hybrid_coassembly(
    config: dict[str, Any] | str | Path,
    mechanism: str | None = None,
    param_overrides: dict[str, float] | None = None,
    state_overrides: dict[str, float] | None = None,
    vesicle_ode_mode: str | None = None,
) -> HybridResult:
    """运行单种机制的油酸 ODE + DNA 纳米管变体积 Gillespie 混合模拟。"""
    cfg = _load_cfg(config)
    mech = mechanism or cfg.get("mechanism", "M2_encapsulate")
    if mech not in MECHANISMS:
        raise ValueError(f"未知机制 {mech!r}，可选 {MECHANISMS}")

    sim_cfg = cfg.get("hybrid", {})
    ode_mode = vesicle_ode_mode or sim_cfg.get("vesicle_ode_mode", "minimal")
    if ode_mode not in VESICLE_ODE_MODES:
        raise ValueError(f"未知 vesicle_ode_mode {ode_mode!r}，可选 {VESICLE_ODE_MODES}")

    req_params = MINIMAL_REQUIRED_PARAMS if ode_mode == "minimal" else REQUIRED_PARAMS
    registry = ParamRegistry.from_dict(cfg["params"])
    params = registry.resolve(req_params)
    if param_overrides:
        params.update(param_overrides)

    st = cfg["state"]
    m0_mM = to_internal(st["env/micelle_lipid"]["value"], st["env/micelle_lipid"]["unit"], "mM", "micelle")
    dna0_mM = to_internal(st["dna/monomer"]["value"], st["dna/monomer"]["unit"], "mM", "dna/monomer")
    seed_ves_mM = 0.0
    if "ves/seed_lipid" in st:
        seed_ves_mM = to_internal(st["ves/seed_lipid"]["value"], st["ves/seed_lipid"]["unit"], "mM", "seed")
    if state_overrides:
        m0_mM = float(state_overrides.get("env/micelle_lipid", m0_mM))
        dna0_mM = float(state_overrides.get("dna/monomer", dna0_mM))
        seed_ves_mM = float(state_overrides.get("ves/seed_lipid", seed_ves_mM))

    t_cfg = cfg["time"]
    t_end_s = to_internal(t_cfg["t_end"]["value"], t_cfg["t_end"]["unit"], "s", "t_end")
    if "save_times_min" in t_cfg:
        save_ts_s = np.asarray(t_cfg["save_times_min"], dtype=np.float64) * 60.0
    else:
        save_ts_s = np.linspace(0.0, t_end_s, int(t_cfg.get("n_points", 25)))

    seed = int(cfg.get("seed", 0))
    n_vesicles = int(sim_cfg.get("n_vesicles", 512))
    n_ves_grid = int(sim_cfg.get("n_ves_grid", 81))
    max_ves_tubes = int(sim_cfg.get("max_ves_tubes", 48))
    n_bulk_boxes = int(sim_cfg.get("n_bulk_boxes", 16))
    bulk_box_um3 = float(sim_cfg.get("bulk_box_volume_um3", 60.0))
    max_bulk_tubes = int(sim_cfg.get("max_bulk_tubes", 256))

    # 1. 宏观油酸成囊与体相平均场基准 ODE（默认使用精简 3 变量版，亦可通过 vesicle_ode_mode="full" 切换完整版）
    bulk_ode = solve_macroscopic_ode(
        params, m0_mM, dna0_mM, t_end_s,
        n_ode_points=int(sim_cfg.get("n_ode_points", 401)),
        seed_vesicle_lipid_mM=seed_ves_mM,
        vesicle_ode_mode=ode_mode,
    )

    # 2. 抽样囊泡闭合时间窗与每个囊泡的连续变体积 ODE 轨迹 V_i(t)
    rng = np.random.default_rng(seed)
    t_close_s, d0_um, ts_ves, vol_ves, area_save, vol_save = sample_vesicle_cohorts(
        rng, bulk_ode, params, save_ts_s, n_vesicles, n_ves_grid
    )

    # 3. 若机制涉及体相预成管捕获（M1 或 M3），运行体相 Gillespie 纳米管池
    jax_key = jax.random.PRNGKey(seed + 17)
    k_bulk, k_ves = jax.random.split(jax_key)
    bulk_pool = None
    if mech in ("M1_capture", "M3_concurrent"):
        bulk_pool = simulate_bulk_solution_gillespie(
            k_bulk, params, dna0_mM, t_end_s,
            n_boxes=n_bulk_boxes,
            box_volume_um3=bulk_box_um3,
            n_bulk_snapshots=n_ves_grid,
            max_bulk_tubes=max_bulk_tubes,
        )

    # 4. 闭合瞬间包封/捕获 + 腔内动态变体积 Gillespie (Carletti & Filisetti 2012)
    # 按初始总 tile 数排序后分块（固定块大小 64）执行 vmap(while_loop)：每个囊泡绑定各自独立的 PRNGKey，
    # 结果与全量整批逐位一致，但避免了小囊泡空转等待极少数超大囊泡完成全部随机事件，提速约 5–8 倍。
    mon0, tubes0 = _prepare_closure_initial_states(
        rng, mech, t_close_s, d0_um, dna0_mM, params, bulk_pool, max_ves_tubes
    )
    allow_intra_nuc = 0.0 if mech == "M1_capture" else 1.0
    ves_keys = np.asarray(jax.random.split(k_ves, n_vesicles))
    ts_ves_np = np.asarray(ts_ves)
    vol_ves_np = np.asarray(vol_ves)

    # Smoluchowski 等渗囊泡融合带来的腔体积增量 ΔV_{i,m} 同步并入对应体积的环境小囊泡游离单体
    dvol_seg = np.clip(np.diff(vol_ves_np, axis=1), 0.0, None)
    t_mid_seg = 0.5 * (ts_ves_np[:, :-1] + ts_ves_np[:, 1:])
    if mech == "M2_encapsulate" or bulk_pool is None:
        c1_seg = np.full_like(t_mid_seg, dna0_mM)
    else:
        c1_seg = np.interp(t_mid_seg, bulk_pool["ts_bulk"], bulk_pool["c1_bulk_mM"])
    lam_inflow = params["xi_mono"] * c1_seg * OMEGA_MM_PER_UM3 * dvol_seg
    seg_inflows_np = rng.poisson(np.clip(lam_inflow, 0.0, None)).astype(np.int64)

    chunk_size = 64
    order = np.argsort(mon0 + seg_inflows_np.sum(axis=-1) + tubes0.sum(axis=-1))
    n_pad = (-n_vesicles) % chunk_size
    padded_order = np.concatenate([order, np.zeros(n_pad, dtype=np.int64)]) if n_pad else order

    n_save = save_ts_s.shape[0]
    out_mon = np.zeros((n_vesicles, n_save), dtype=np.int64)
    out_tub = np.zeros((n_vesicles, n_save, max_ves_tubes), dtype=np.int64)
    out_born = np.zeros((n_vesicles, n_save), dtype=bool)
    out_ev = np.zeros((n_vesicles,), dtype=np.int32)
    out_ovf = np.zeros((n_vesicles,), dtype=bool)

    save_ts_jax = jnp.asarray(save_ts_s, dtype=jnp.float64)
    for start in range(0, padded_order.size, chunk_size):
        idx_chunk = padded_order[start:start + chunk_size]
        valid = min(chunk_size, n_vesicles - start)
        chunk_res = _batched_variable_volume_ssa(
            jnp.asarray(ves_keys[idx_chunk]),
            jnp.asarray(ts_ves_np[idx_chunk]),
            jnp.asarray(vol_ves_np[idx_chunk]),
            jnp.asarray(mon0[idx_chunk], dtype=jnp.int64),
            jnp.asarray(tubes0[idx_chunk], dtype=jnp.int64),
            jnp.asarray(seg_inflows_np[idx_chunk], dtype=jnp.int64),
            save_ts_jax,
            jnp.float64(params["k_nuc_dna"]),
            jnp.float64(params["n_nuc_dna"]),
            jnp.float64(params["k_elong"]),
            jnp.float64(params["c_crit_dna"]),
            jnp.float64(params["k_join"]),
            jnp.float64(allow_intra_nuc),
            max_events=120_000,
        )
        real_idx = idx_chunk[:valid]
        out_mon[real_idx] = np.asarray(chunk_res["monomers"])[:valid]
        out_tub[real_idx] = np.asarray(chunk_res["tubes"])[:valid]
        out_born[real_idx] = np.asarray(chunk_res["born"])[:valid]
        out_ev[real_idx] = np.asarray(chunk_res["event_count"])[:valid]
        out_ovf[real_idx] = np.asarray(chunk_res["overflow"])[:valid]

    ssa_out = {
        "monomers": jnp.asarray(out_mon),
        "tubes": jnp.asarray(out_tub),
        "born": jnp.asarray(out_born),
        "event_count": out_ev,
        "overflow": out_ovf,
    }

    # 5. 映射至配对 T/F 显微镜观测量与统计判别指标
    metrics_jax = vesicle_coassembly_metrics(
        ssa_out["born"],
        area_save,
        vol_save,
        ssa_out["monomers"],
        ssa_out["tubes"],
        c0_dna_mM=dna0_mM,
        tile_length_um=params["tile_length"],
        tiles_per_ring=params["tiles_per_ring"],
        det_d_min_um=params["det_d_min"],
        det_d_width_um=params["det_d_width"],
        min_visible_tube_um=params["min_visible_tube"],
    )
    metrics_np = {k: np.asarray(v) for k, v in metrics_jax.items()}
    summary = summarize_by_time_and_size(metrics_jax, save_ts_s)

    return HybridResult(
        mechanism=mech,
        save_ts_s=save_ts_s,
        bulk_ode=bulk_ode,
        t_close_s=t_close_s,
        d0_um=d0_um,
        metrics=metrics_np,
        summary=summary,
        overflow_count=int(np.sum(np.asarray(ssa_out["overflow"]))),
        mean_events_per_vesicle=float(np.mean(np.asarray(ssa_out["event_count"]))),
        vesicle_ode_mode=ode_mode,
    )
