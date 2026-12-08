"""噪声模型：观测值的对数似然。拟合时由分析层调用，不写进拟合脚本（设计方案原则 6）。"""

from __future__ import annotations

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
