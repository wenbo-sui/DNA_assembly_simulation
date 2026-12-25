"""噪声模型：观测值的对数似然。拟合时由分析层调用，不写进拟合脚本（设计方案原则 6）。"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

_LOG_2PI = jnp.log(2.0 * jnp.pi)


def proportional_gaussian_loglik(model: Array, data: Array, rel_sigma: Array, floor: Array) -> Array:
    """浊度：data ~ N(model, σ²)，σ = rel_sigma · |model| + floor（比例噪声加仪器底噪）。"""
    sigma = rel_sigma * jnp.abs(model) + floor
    r = (data - model) / sigma
    return jnp.sum(-0.5 * r**2 - jnp.log(sigma) - 0.5 * _LOG_2PI)


def lognormal_loglik(model: Array, data: Array, sigma_log: Array) -> Array:
    """DLS Z-average：ln data ~ N(ln model, σ²)。"""
    r = (jnp.log(data) - jnp.log(model)) / sigma_log
    return jnp.sum(-0.5 * r**2 - jnp.log(sigma_log * data) - 0.5 * _LOG_2PI)


def multinomial_loglik(prob: Array, counts: Array, eps: float = 1e-300) -> Array:
    """每个时间点测量到的囊泡落在各格子的计数 ~ Multinomial(N, prob)。prob: [..., cells]。"""
    n = counts.sum(axis=-1)
    log_coef = jax.scipy.special.gammaln(n + 1) - jax.scipy.special.gammaln(counts + 1).sum(axis=-1)
    return jnp.sum(log_coef + jnp.sum(counts * jnp.log(prob + eps), axis=-1))


def poisson_loglik(mean: Array, counts: Array, mask: Array | None = None) -> Array:
    """每个视野检测到的囊泡数 ~ Poisson(mean)；可选 mask 屏蔽不同时间点不等视野数的填充位。"""
    safe_mean = jnp.where(counts > 0, jnp.maximum(mean, 1e-300), 1.0)
    term = jnp.where(counts > 0, counts * jnp.log(safe_mean), 0.0)
    ll = term - mean - jax.scipy.special.gammaln(counts + 1)
    if mask is not None:
        ll = jnp.where(mask > 0, ll, 0.0)
    return jnp.sum(ll)
