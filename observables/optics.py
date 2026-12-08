"""囊泡散射光学：薄球壳的 Rayleigh–Gans–Debye（RGD）近似。纯 JAX 函数，SI 单位（m）。

适用条件：|m − 1| ≪ 1 且 2kR|m − 1| ≪ 1。脂质膜在水中 m ≈ 1.09，膜很薄，对 1 µm 以下的
囊泡成立。Rayleigh 近似（I ∝ r⁶）只在 qR ≪ 1 时成立；100 nm 以上的囊泡必须带形状因子。

近似：非球形（ν < 1）囊泡按“等面积球壳”计算，散射物质量正比于膜面积。
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

# 对 cosθ ∈ [−1, 1] 做 Gauss–Legendre 求积；64 点在 R ≤ 1 µm、λ ≥ 400 nm 时相对误差 < 1e-10
_GL_N = 64
GL_X, GL_W = (jnp.asarray(a) for a in np.polynomial.legendre.leggauss(_GL_N))


def wavenumber(wavelength_vacuum: Array, ri_medium: Array) -> Array:
    """介质中的波数 k = 2π n / λ₀（1/m）。"""
    return 2.0 * jnp.pi * ri_medium / wavelength_vacuum


def scattering_vector(k: Array, theta: Array) -> Array:
    """q = 2k sin(θ/2)（1/m）。"""
    return 2.0 * k * jnp.sin(theta / 2.0)


def shell_form_factor(q: Array, radius: Array) -> Array:
    """无限薄球壳的形状因子 P(q) = [sin(qR)/(qR)]²；P(0) = 1，首个零点 qR = π。"""
    return jnp.sinc(q * radius / jnp.pi) ** 2  # jnp.sinc(x) = sin(πx)/(πx)


def rgd_prefactor(k: Array, ri_rel: Array, scattering_volume: Array) -> Array:
    """RGD 前向微分截面 dC/dΩ(θ=0) = k⁴ (m−1)² V² / (4π²)（m²/sr），不含偏振因子。"""
    return k**4 * (ri_rel - 1.0) ** 2 * scattering_volume**2 / (4.0 * jnp.pi**2)


def shell_cross_section(radius: Array, area: Array, k: Array, ri_rel: Array, thickness: Array) -> Array:
    """非偏振光下薄球壳的总散射截面 C_sca（m²），对散射角数值积分。

    C = pref · 2π ∫_{-1}^{1} P(q(x) R) · (1 + x²)/2 dx，x = cosθ，q = k √(2(1 − x))。
    radius、area 可以是任意形状的数组，积分维度加在最后。
    """
    pref = rgd_prefactor(k, ri_rel, area * thickness)
    q = k * jnp.sqrt(2.0 * (1.0 - GL_X))  # (Q,)
    p = shell_form_factor(q, radius[..., None])  # (..., Q)
    angular = jnp.sum(GL_W * p * (1.0 + GL_X**2) / 2.0, axis=-1)
    return pref * 2.0 * jnp.pi * angular
