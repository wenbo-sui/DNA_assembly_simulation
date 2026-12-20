"""动态变体积中的精确 Gillespie 随机模拟算法（纯 JAX，支持 jit 与 vmap）。

核心文献依据：
1. Carletti, T. & Filisetti, A. "The Stochastic Evolution of a Protocell: The Gillespie
   Algorithm in a Dynamically Varying Volume." Computational and Mathematical Methods in
   Medicine 2012, Article ID 423627 (2012), doi:10.1155/2012/423627。
   —— 当原细胞体积 V(t) 动态变化时，m 阶反应的微观倾向 a_µ(X, t) ∝ V(t)^{-(m-1)} 显式依赖时间，
      下一次随机反应等待时间 τ 由非齐次生存积分方程确定：
          ∫_{t}^{t+τ} A_0(X(t), V(s)) ds = -ln u_1,   u_1 ~ U(0, 1)，
      随后在时刻 t* = t + τ 按瞬时倾向占比 a_µ(X, V(t*)) / A_0(X, V(t*)) 抽样触发通道。
2. Anderson, D. F. "A modified Next Reaction Method for simulating chemical systems with
   time dependent propensities and delays." J. Chem. Phys. 127, 214107 (2007),
   doi:10.1063/1.2799998（内部单位速率泊松时钟剩余预算 Λ 表示）。
3. Mardanlou et al. (2018) Nat. Comput. 17, 183 & Mohammed & Schulman (2013) Nano Lett. 13, 4006
   （DNA 纳米管离散 tile 成核、双端可逆附着/解离、亚临界核解体、端对端连接）。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from plugins.dna_nanotube.physics import OMEGA_MM_PER_UM3


def _phi1(x: Array) -> Array:
    """φ_1(x) = (e^x − 1) / x；在 x → 0 处用泰勒级数消除数值抵消，常体积 (x = 0) 精确返回 1。"""
    small = jnp.abs(x) < 1e-7
    safe_x = jnp.where(small, 1.0, x)
    return jnp.where(small, 1.0 + 0.5 * x + (x**2) / 6.0 + (x**3) / 24.0, jnp.expm1(safe_x) / safe_x)


def _falling_factorial(n_items: Array, order: Array) -> Array:
    """下降阶乘 N · (N − 1) · ... · (N − order + 1)；当 N < order 时精确为 0。"""
    n_int = jnp.int32(jnp.round(order))

    def body(j, acc):
        term = jnp.maximum(n_items - jnp.int64(j), jnp.int64(0)).astype(jnp.float64)
        return acc * term

    return jax.lax.fori_loop(0, n_int, body, jnp.float64(1.0))


def _propensity_coeffs(
    monomers: Array,
    tubes: Array,
    k_nuc: Array,
    n_nuc: Array,
    k_elong: Array,
    c_crit: Array,
    k_join: Array,
    allow_nucleation: Array,
) -> tuple[Array, Array, Array]:
    """将总倾向分解为与时间无关的三项体积幂次系数：
        A_0(X, V) = C_0 · V^0 + C_1 · V^{-1} + C_n · V^{-(n_nuc - 1)}。
    """
    active = tubes > 0
    n_t = jnp.sum(active).astype(jnp.float64)
    n_1 = jnp.maximum(monomers, 0).astype(jnp.float64)
    max_tubes = tubes.shape[0]
    has_slot = jnp.where(n_t < float(max_tubes), 1.0, 0.0)

    k_off = k_elong * c_crit
    c0 = k_off * n_t
    c1 = (k_elong * n_1 * n_t + k_join * n_t * jnp.maximum(n_t - 1.0, 0.0)) / OMEGA_MM_PER_UM3

    ff = _falling_factorial(monomers, n_nuc)
    p = n_nuc - 1.0
    denom = jnp.power(c_crit * OMEGA_MM_PER_UM3, p)
    cn = allow_nucleation * has_slot * k_nuc * ff / jnp.maximum(denom, 1e-300)
    return c0, c1, cn


def _segment_hazard(
    dt: Array, v_start: Array, g_rate: Array, c0: Array, c1: Array, cn: Array, p_nuc: Array
) -> Array:
    """分段指数体积轨迹 V(t_a + u) = V_a · exp(g · u) 在 [0, dt] 上的精确倾向积分 ∫_0^{dt} A_0 ds。"""
    h0 = c0
    h1 = (c1 / v_start) * _phi1(-g_rate * dt)
    hn = (cn / jnp.power(v_start, p_nuc)) * _phi1(-p_nuc * g_rate * dt)
    return dt * (h0 + h1 + hn)


def _instant_propensities(
    vol: Array,
    monomers: Array,
    tubes: Array,
    k_nuc: Array,
    n_nuc: Array,
    k_elong: Array,
    c_crit: Array,
    k_join: Array,
    allow_nucleation: Array,
) -> tuple[Array, Array, Array, Array]:
    """给定瞬时体积 V(t*)，返回四个通道的瞬时倾向 (a_nuc, a_add, a_det, a_join)。"""
    active = tubes > 0
    n_t = jnp.sum(active).astype(jnp.float64)
    n_1 = jnp.maximum(monomers, 0).astype(jnp.float64)
    has_slot = jnp.where(n_t < float(tubes.shape[0]), 1.0, 0.0)
    omega = OMEGA_MM_PER_UM3 * vol

    ff = _falling_factorial(monomers, n_nuc)
    p = n_nuc - 1.0
    a_nuc = allow_nucleation * has_slot * k_nuc * ff / jnp.maximum(jnp.power(c_crit * omega, p), 1e-300)
    a_add = (k_elong / omega) * n_1 * n_t
    a_det = (k_elong * c_crit) * n_t
    a_join = (k_join / omega) * n_t * jnp.maximum(n_t - 1.0, 0.0)
    return a_nuc, a_add, a_det, a_join


def _solve_jump_dt(
    dt_max: Array,
    target_hazard: Array,
    h_max: Array,
    v_start: Array,
    g_rate: Array,
    c0: Array,
    c1: Array,
    cn: Array,
    p_nuc: Array,
) -> Array:
    """在 [0, dt_max] 内用 8 步带区间保护的 Newton–二分法精确求解 ∫_0^{dt*} A_0 ds = target_hazard。"""
    lo0 = jnp.float64(0.0)
    hi0 = dt_max
    dt0 = dt_max * jnp.clip(target_hazard / jnp.maximum(h_max, 1e-300), 0.0, 1.0)

    def body(_, carry):
        lo, hi, dt = carry
        h = _segment_hazard(dt, v_start, g_rate, c0, c1, cn, p_nuc)
        f = h - target_hazard
        lo_new = jnp.where(f < 0.0, dt, lo)
        hi_new = jnp.where(f >= 0.0, dt, hi)
        v_cur = v_start * jnp.exp(g_rate * dt)
        df = c0 + c1 / v_cur + cn / jnp.power(v_cur, p_nuc)
        cand = dt - f / jnp.maximum(df, 1e-300)
        in_bracket = (cand > lo_new) & (cand < hi_new)
        dt_next = jnp.where(in_bracket, cand, 0.5 * (lo_new + hi_new))
        return lo_new, hi_new, dt_next

    _, _, dt_star = jax.lax.fori_loop(0, 8, body, (lo0, hi0, dt0))
    return jnp.clip(dt_star, 0.0, dt_max)


def _pick_active_index(tubes: Array, rank_1based: Array) -> Array:
    """在活跃纳米管槽位 (tubes > 0) 中定位第 rank_1based (1..N_T) 个活跃槽位的数组下标。"""
    active = tubes > 0
    cum = jnp.cumsum(active.astype(jnp.int32))
    return jnp.argmax(active & (cum == rank_1based))


def _apply_reaction(
    key: Array,
    vol_star: Array,
    monomers: Array,
    tubes: Array,
    k_nuc: Array,
    n_nuc: Array,
    k_elong: Array,
    c_crit: Array,
    k_join: Array,
    allow_nucleation: Array,
) -> tuple[Array, Array]:
    """在跳跃时刻 t* 按瞬时倾向抽样反应并更新离散状态 (monomers, tubes)，严格保持 tile 总数守恒。"""
    k_chan, k_r1, k_r2 = jax.random.split(key, 3)
    a_nuc, a_add, a_det, a_join = _instant_propensities(
        vol_star, monomers, tubes, k_nuc, n_nuc, k_elong, c_crit, k_join, allow_nucleation
    )
    a_tot = a_nuc + a_add + a_det + a_join
    u = jax.random.uniform(k_chan) * jnp.maximum(a_tot, 1e-300)

    n_nuc_i64 = jnp.int64(jnp.round(n_nuc))
    active = tubes > 0
    n_t = jnp.maximum(jnp.sum(active).astype(jnp.int32), 1)
    r1 = jax.random.randint(k_r1, (), 1, n_t + 1)
    idx1 = _pick_active_index(tubes, r1)

    # 1. 初级成核：占用第一个空槽位，消耗 n_nuc 个单体
    empty_idx = jnp.argmax(~active)
    can_nuc = (~active[empty_idx]) & (monomers >= n_nuc_i64)
    mon_nuc = jnp.where(can_nuc, monomers - n_nuc_i64, monomers)
    tub_nuc = jnp.where(can_nuc, tubes.at[empty_idx].set(n_nuc_i64), tubes)

    # 2. 单体附着延伸：选中活跃管 +1，游离单体 -1
    can_add = (tubes[idx1] > 0) & (monomers >= 1)
    mon_add = jnp.where(can_add, monomers - 1, monomers)
    tub_add = jnp.where(can_add, tubes.at[idx1].add(1), tubes)

    # 3. 端部解离：若 m_k > n_nuc 则 -1；若 m_k == n_nuc 则临界核解体释放全部 m_k 个单体
    m_cur = tubes[idx1]
    dissolve = (m_cur > 0) & (m_cur <= n_nuc_i64)
    shrink = m_cur > n_nuc_i64
    mon_det = jnp.where(dissolve, monomers + m_cur, jnp.where(shrink, monomers + 1, monomers))
    tub_det = jnp.where(dissolve, tubes.at[idx1].set(0), jnp.where(shrink, tubes.at[idx1].add(-1), tubes))

    # 4. 端对端连接：均匀抽取两个不同活跃槽位 (r1, r2)，合并至 idx1 并清空 idx2（单体数不变）
    n_t_join = jnp.maximum(n_t - 1, 1)
    offset = jax.random.randint(k_r2, (), 1, n_t_join + 1)
    r2 = ((r1 - 1 + offset) % n_t) + 1
    idx2 = _pick_active_index(tubes, r2)
    can_join = (jnp.sum(active) >= 2) & (idx1 != idx2)
    tub_join = jnp.where(
        can_join,
        tubes.at[idx1].add(tubes[idx2]).at[idx2].set(0),
        tubes,
    )

    is_nuc = u < a_nuc
    is_add = (~is_nuc) & (u < a_nuc + a_add)
    is_det = (~is_nuc) & (~is_add) & (u < a_nuc + a_add + a_det)
    has_event = a_tot > 0.0

    new_mon = jnp.where(
        ~has_event,
        monomers,
        jnp.where(is_nuc, mon_nuc, jnp.where(is_add, mon_add, jnp.where(is_det, mon_det, monomers))),
    )
    new_tub = jnp.where(
        ~has_event,
        tubes,
        jnp.where(is_nuc, tub_nuc, jnp.where(is_add, tub_add, jnp.where(is_det, tub_det, tub_join))),
    )
    return new_mon, new_tub


def simulate_variable_volume_gillespie(
    key: Array,
    ts_grid: Array,
    vol_grid: Array,
    monomers0: Array,
    tubes0: Array,
    save_ts: Array,
    k_nuc: Array,
    n_nuc: Array,
    k_elong: Array,
    c_crit: Array,
    k_join: Array,
    allow_nucleation: Array = jnp.float64(1.0),
    seg_monomer_inflow: Array | None = None,
    max_events: int = 250_000,
) -> dict[str, Array]:
    """在动态变化体积轨迹 V(t) = (ts_grid, vol_grid) 上运行精确变体积 Gillespie 模拟。

    参数：
        ts_grid:  单调递增时间网格 [M] (s)，起点 ts_grid[0] 为该腔室起始/闭合时刻
        vol_grid: 对应时刻的体积 V(t) [M] (µm³)，均严格为正
        monomers0: 初始游离 tile 整数拷贝数 (int64)
        tubes0:    初始纳米管槽位数组 [K_max] (int64)
        save_ts:  单调递增的观测保存时间点 [S] (s)
        seg_monomer_inflow: 可选 [M - 1] (int64)，各时间网格段内因等渗小囊泡并入带来的游离单体增量；
                            默认 None（全 0，封闭变体积腔室严格满足单体+管 tile 总数恒定）。

    返回字典：
        monomers:     [S] 各观测时间点的游离单体数（在 ts_grid[0] 之前为 0）
        tubes:        [S, K_max] 各观测时间点的纳米管离散 tile 长度数组
        born:         [S] 布尔数组，save_ts >= ts_grid[0] 时为 True
        event_count:  实际触发的随机反应总次数
        overflow:     若活跃管数曾触及槽位上限 K_max 则为 True
    """
    ts_grid = jnp.asarray(ts_grid, dtype=jnp.float64)
    vol_grid = jnp.asarray(vol_grid, dtype=jnp.float64)
    save_ts = jnp.asarray(save_ts, dtype=jnp.float64)
    mon0 = jnp.asarray(monomers0, dtype=jnp.int64)
    tub0 = jnp.asarray(tubes0, dtype=jnp.int64)

    n_grid = ts_grid.shape[0]
    if seg_monomer_inflow is None:
        inflow_arr = jnp.zeros((n_grid - 1,), dtype=jnp.int64)
    else:
        inflow_arr = jnp.asarray(seg_monomer_inflow, dtype=jnp.int64)
    n_save = save_ts.shape[0]
    k_max = tub0.shape[0]
    p_nuc = jnp.asarray(n_nuc, dtype=jnp.float64) - 1.0

    # 跳过早于腔室闭合时刻 ts_grid[0] 的观测点（其输出保持为 0，born 标记为 False）
    born = save_ts >= (ts_grid[0] - 1e-12)
    init_save_idx = jnp.sum(save_ts < (ts_grid[0] - 1e-12)).astype(jnp.int32)

    k_init, k_loop = jax.random.split(key)
    lam0 = jax.random.exponential(k_init, dtype=jnp.float64)

    out_mon0 = jnp.zeros((n_save,), dtype=jnp.int64)
    out_tub0 = jnp.zeros((n_save, k_max), dtype=jnp.int64)

    init_carry = (
        jnp.int32(0),          # seg_idx
        ts_grid[0],            # t_cur
        lam0,                  # lambda_rem
        k_loop,                # rng key
        mon0,                  # monomers
        tub0,                  # tubes
        init_save_idx,         # save_idx
        out_mon0,              # out_mon
        out_tub0,              # out_tub
        jnp.int32(0),          # event_count
        jnp.bool_(False),      # overflow
    )

    def cond_fn(carry):
        _, _, _, _, _, _, save_idx, _, _, ev_cnt, _ = carry
        return (save_idx < n_save) & (ev_cnt < max_events)

    def body_fn(carry):
        seg_idx, t_cur, lam_rem, rng, mon, tub, save_idx, out_mon, out_tub, ev_cnt, ovf = carry
        ovf_now = ovf | (jnp.sum(tub > 0) >= k_max)

        # 若当前时间已到达下一个观测时间点（或网格已走完），记录快照并推进 save_idx
        t_save = save_ts[jnp.minimum(save_idx, n_save - 1)]
        at_save = (save_idx < n_save) & ((t_cur >= t_save - 1e-12) | (seg_idx >= n_grid - 1))

        def record_branch(_):
            new_out_mon = out_mon.at[save_idx].set(mon)
            new_out_tub = out_tub.at[save_idx].set(tub)
            return (
                seg_idx, t_cur, lam_rem, rng, mon, tub,
                save_idx + jnp.int32(1), new_out_mon, new_out_tub, ev_cnt, ovf_now,
            )

        def step_branch(_):
            s_idx = jnp.minimum(seg_idx, n_grid - 2)
            t0_seg = ts_grid[s_idx]
            t1_seg = ts_grid[s_idx + 1]
            v0_seg = vol_grid[s_idx]
            v1_seg = vol_grid[s_idx + 1]
            dt_seg = jnp.maximum(t1_seg - t0_seg, 1e-30)
            g_rate = jnp.log(v1_seg / v0_seg) / dt_seg
            v_cur = v0_seg * jnp.exp(g_rate * (t_cur - t0_seg))

            t_target = jnp.where(save_idx < n_save, jnp.minimum(t1_seg, t_save), t1_seg)
            dt_avail = jnp.maximum(t_target - t_cur, 0.0)

            c0, c1, cn = _propensity_coeffs(
                mon, tub, k_nuc, n_nuc, k_elong, c_crit, k_join, allow_nucleation
            )
            h_avail = _segment_hazard(dt_avail, v_cur, g_rate, c0, c1, cn, p_nuc)

            def no_jump(_):
                reach_seg_end = t_target >= (t1_seg - 1e-13)
                next_seg = jnp.where(reach_seg_end, seg_idx + jnp.int32(1), seg_idx)
                mon_after = jnp.where(reach_seg_end, mon + inflow_arr[s_idx], mon)
                return (
                    next_seg, t_target, jnp.maximum(lam_rem - h_avail, 0.0),
                    rng, mon_after, tub, save_idx, out_mon, out_tub, ev_cnt, ovf_now,
                )

            def do_jump(_):
                dt_star = _solve_jump_dt(
                    dt_avail, lam_rem, h_avail, v_cur, g_rate, c0, c1, cn, p_nuc
                )
                t_star = t_cur + dt_star
                v_star = v_cur * jnp.exp(g_rate * dt_star)
                rng_next, k_rxn, k_exp = jax.random.split(rng, 3)
                mon_next, tub_next = _apply_reaction(
                    k_rxn, v_star, mon, tub, k_nuc, n_nuc, k_elong, c_crit, k_join, allow_nucleation
                )
                lam_next = jax.random.exponential(k_exp, dtype=jnp.float64)
                return (
                    seg_idx, t_star, lam_next, rng_next, mon_next, tub_next,
                    save_idx, out_mon, out_tub, ev_cnt + jnp.int32(1), ovf_now,
                )

            return jax.lax.cond((h_avail >= lam_rem) & (h_avail > 0.0), do_jump, no_jump, operand=None)

        return jax.lax.cond(at_save, record_branch, step_branch, operand=None)

    final = jax.lax.while_loop(cond_fn, body_fn, init_carry)
    _, _, _, _, _, _, _, out_mon, out_tub, ev_cnt, ovf = final
    return {
        "monomers": out_mon,
        "tubes": out_tub,
        "born": born,
        "event_count": ev_cnt,
        "overflow": ovf,
    }
