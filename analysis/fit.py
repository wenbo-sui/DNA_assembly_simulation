"""MAP / MLE、Laplace 近似与 profile likelihood。

优化在标准化的 z 空间进行（见 priors.py），用 scipy L-BFGS-B，梯度由 JAX 对整个 ODE 求解反向传播得到。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from analysis.problem import InferenceProblem

CHI2_1_95 = 3.841458820694124  # χ²₁ 的 95% 分位数：逐点 95% 置信区间的阈值


@dataclass
class FitResult:
    z: np.ndarray
    theta: dict[str, float]
    objective: float
    success: bool
    n_eval: int
    message: str


def _make_vg(fun):
    vg = jax.jit(jax.value_and_grad(fun))

    def wrapped(z):
        try:
            v, g = vg(jnp.asarray(z))
            v, g = float(v), np.asarray(g, dtype=np.float64)
        except Exception:  # 求解失败（如步数超限）：视为极差的点
            return 1e30, np.zeros_like(z)
        if not np.isfinite(v) or not np.all(np.isfinite(g)):
            return 1e30, np.zeros_like(z)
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
    res = minimize(f, np.asarray(z0, dtype=np.float64)[free], jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-6})
    return full(res.x), float(res.fun), bool(res.success), int(res.nfev), str(res.message)


class Fitter:
    def __init__(self, problem: InferenceProblem):
        self.problem = problem
        self.vg_post = _make_vg(problem.neg_log_post_z)
        self.vg_lik = _make_vg(problem.neg_loglik_z)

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
