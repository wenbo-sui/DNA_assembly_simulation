"""MAP / MLE、Laplace 近似与 profile likelihood。

优化在标准化的 z 空间进行（见 priors.py），用 scipy L-BFGS-B，梯度由 JAX 对整个 ODE 求解反向传播得到。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from analysis.problem import InferenceProblem

CHI2_1_95 = 3.841458820694124
Z_BOUND = 8.0  # 标准化参数的搜索范围：先验 ±8σ
GRAD_TOL = 1e-3  # 判断收敛的相对投影梯度阈值  # χ²₁ 的 95% 分位数：逐点 95% 置信区间的阈值


@dataclass
class FitResult:
    z: np.ndarray
    theta: dict[str, float]
    objective: float
    success: bool
    n_eval: int
    message: str


def _make_vg(fun, get_data):
    """包装目标函数：jit + 失败处理。

    fun(z, data)：数据作为参数传入 jit 函数（get_data() 在每次调用时取当前数据），
    这样同一个 Fitter 在 set_data 换数据后仍然正确，且数据形状不变时不会重新编译。

    求解失败（步数超限、NaN）时不能返回“极大值 + 零梯度”：L-BFGS 会把零梯度当成收敛而停在原地。
    这里返回以最近一个成功点为中心的二次惩罚墙，值大于该点，梯度指向远离它的方向，线搜索会自然回退。
    """
    vg = jax.jit(jax.value_and_grad(fun))
    state = {"warned": 0, "z_good": None, "v_good": None, "data": None}

    def bad(z, reason):
        if state["warned"] < 3:  # 静默吞掉失败会掩盖模型错误：前几次打印原因
            warnings.warn(f"目标函数在 z={np.round(z, 3)} 处失败：{reason}", RuntimeWarning, stacklevel=3)
        state["warned"] += 1
        if state["z_good"] is None:
            return 1e30, np.zeros_like(z)
        dz = z - state["z_good"]
        wall = 1e6
        return state["v_good"] + wall * (1.0 + dz @ dz), 2.0 * wall * dz

    def wrapped(z):
        data = get_data()
        if data is not state["data"]:  # 换了数据：上一份数据的“最近成功点”不再适用于惩罚墙
            state["data"], state["z_good"], state["v_good"] = data, None, None
        try:
            v, g = vg(jnp.asarray(z), data)
            v, g = float(v), np.asarray(g, dtype=np.float64)
        except Exception as e:
            return bad(z, f"{type(e).__name__}: {str(e).splitlines()[0][:200]}")
        if not np.isfinite(v):
            return bad(z, f"目标函数值 {v}")
        if not np.all(np.isfinite(g)):
            return bad(z, f"梯度含 NaN/Inf：{g}")
        state["z_good"], state["v_good"] = np.array(z, dtype=np.float64), v
        return v, g

    return wrapped


def _minimize(vg, z0, fixed: dict[int, float] | None = None, maxiter: int = 500) -> tuple[np.ndarray, float, bool, int, str]:
    """在 z 空间最小化；fixed 中的分量固定不动（用于 profile）。"""
    fixed = fixed or {}
    free = [i for i in range(len(z0)) if i not in fixed]

    def full(zf):
        z = np.array(z0, dtype=np.float64)
        z[free] = zf
        for i, v in fixed.items():
            z[i] = v
        return z

    def f(zf):
        v, g = vg(full(zf))
        return v, g[free]

    if not free:
        v, _ = vg(full(np.array([])))
        return full(np.array([])), v, True, 1, "no free parameters"
    # z 已按先验标准化：限制在 ±Z_BOUND 内。否则 L-BFGS 的首步可能跳到 z ~ 1e3（梯度量级 1e3 时），
    # 在那里 ODE 求解失败，线搜索被打乱而提前“收敛”。
    res = minimize(f, np.clip(np.asarray(z0, dtype=np.float64)[free], -Z_BOUND, Z_BOUND), jac=True,
                   method="L-BFGS-B", bounds=[(-Z_BOUND, Z_BOUND)] * len(free),
                   options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-6})
    # 最优点附近梯度带有自适应求解器的噪声，线搜索常以 ABNORMAL 结束；此时以投影梯度是否足够小判断收敛
    ok = bool(res.success)
    if not ok:
        _, g = f(res.x)
        at_lower, at_upper = res.x <= -Z_BOUND + 1e-9, res.x >= Z_BOUND - 1e-9
        g_proj = np.where((at_lower & (g > 0)) | (at_upper & (g < 0)), 0.0, g)
        ok = float(np.max(np.abs(g_proj))) < GRAD_TOL * max(1.0, abs(float(res.fun)))
    return full(res.x), float(res.fun), ok, int(res.nfev), str(res.message)


class Fitter:
    def __init__(self, problem: InferenceProblem):
        self.problem = problem
        get_data = lambda: problem.data_arrays  # noqa: E731
        self.vg_post = _make_vg(problem.neg_log_post_z, get_data)
        self.vg_lik = _make_vg(problem.neg_loglik_z, get_data)

    def _result(self, z, obj, ok, n, msg) -> FitResult:
        theta = {k: float(v) for k, v in self.problem.theta_from_z(jnp.asarray(z)).items()}
        return FitResult(z, theta, obj, ok, n, msg)

    def map(self, z0: np.ndarray | None = None) -> FitResult:
        z0 = np.zeros(len(self.problem.transforms)) if z0 is None else z0
        return self._result(*_minimize(self.vg_post, z0))

    def mle(self, z0: np.ndarray) -> FitResult:
        return self._result(*_minimize(self.vg_lik, z0))

    def laplace(self, z: np.ndarray) -> dict[str, np.ndarray]:
        """z 空间中负对数后验的 Hessian（Fisher 信息 + 先验）及其特征分解。"""
        # diffrax 的反向模式伴随不支持再套前向模式（jax.hessian = jacfwd∘jacrev），
        # 参数维数小，改用梯度的中心差分
        h = self._fd_hessian(np.asarray(z, dtype=np.float64))
        evals, evecs = np.linalg.eigh(h)
        cov = np.linalg.pinv(h)
        return {"hessian": h, "eigvals": evals, "eigvecs": evecs, "sd_z": np.sqrt(np.clip(np.diag(cov), 0, None))}

    def _fd_hessian(self, z: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        n = len(z)
        h = np.empty((n, n))
        for i in range(n):
            dz = np.zeros(n)
            dz[i] = eps
            h[i] = (self.vg_post(z + dz)[1] - self.vg_post(z - dz)[1]) / (2 * eps)
        return 0.5 * (h + h.T)

    def profile(self, mle: FitResult, index: int, offsets: np.ndarray) -> dict[str, np.ndarray]:
        """固定第 index 个参数于 z_mle + offset，重新优化其余参数；返回 Δ = 2(NLL − NLL_min)。

        从 MLE 向两侧依次推进，每个点以前一个点的解为初值（热启动）。
        """
        z_hat = mle.z
        values = np.empty(len(offsets))
        others = np.empty((len(offsets), len(z_hat)))
        order = np.argsort(offsets)
        center = int(np.argmin(np.abs(offsets[order])))
        for direction in (range(center, len(order)), range(center - 1, -1, -1)):
            z_prev = z_hat.copy()
            for k in direction:
                j = order[k]
                z_start = z_prev.copy()
                z_start[index] = z_hat[index] + offsets[j]
                z_opt, nll, *_ = _minimize(self.vg_lik, z_start, fixed={index: z_start[index]})
                values[j] = nll
                others[j] = z_opt
                z_prev = z_opt
        t = self.problem.transforms[index]
        theta_grid = np.array([float(t.to_theta(z_hat[index] + o)) for o in offsets])
        return {
            "offsets_z": offsets,
            "theta": theta_grid,
            "delta": 2.0 * (values - mle.objective),
            "z_others": others,
        }


@dataclass
class Identifiability:
    name: str
    status: str  # identifiable / practically_non_identifiable
    ci_low: float | None
    ci_high: float | None
    notes: list[str] = field(default_factory=list)


def classify_profile(name: str, prof: dict[str, np.ndarray]) -> Identifiability:
    """逐点 95% 置信区间：Δ 在两侧都越过 χ²₁ 阈值才算可辨识。"""
    order = np.argsort(prof["theta"])
    th, d = prof["theta"][order], prof["delta"][order]
    i0 = int(np.argmin(d))

    def crossing(rng):
        prev = i0
        for i in rng:
            if d[i] >= CHI2_1_95:
                # 线性插值求越过阈值的位置
                f = (CHI2_1_95 - d[prev]) / (d[i] - d[prev])
                return th[prev] + f * (th[i] - th[prev])
            prev = i
        return None

    lo, hi = crossing(range(i0 - 1, -1, -1)), crossing(range(i0 + 1, len(th)))
    status = "identifiable" if lo is not None and hi is not None else "practically_non_identifiable"
    notes = []
    if lo is None:
        notes.append("下侧在扫描范围内未越过阈值")
    if hi is None:
        notes.append("上侧在扫描范围内未越过阈值")
    return Identifiability(name, status, lo, hi, notes)
