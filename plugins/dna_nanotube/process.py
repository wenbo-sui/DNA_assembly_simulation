"""DNA 纳米管体相组装的 Process 包装（可微融合路径版，可直接接入 core.run.run）。"""

from __future__ import annotations

import jax.numpy as jnp

from core.process import Params, State
from plugins.dna_nanotube import physics
from plugins.population.grid import safe_ratio


class BulkNanotubeMoment:
    """体相 DNA 纳米管成核-延伸-连接矩方程（Mardanlou et al. 2018; Pacella et al. 2020）。

    内部浓度使用 nM（O(1)–O(100) 自然量级），保证与 DeNovoVesiculation 融合求解时无量级断层。
    """

    name = "dna_nanotube.bulk_moment"
    parameters = {
        "k_nuc_dna": "1/s",
        "n_nuc_dna": "dimensionless",
        "k_elong": "1/(nM*s)",
        "c_crit_dna": "nM",
        "k_join": "1/(nM*s)",
        "tile_length": "um",
        "tiles_per_ring": "dimensionless",
    }
    inputs = {
        "dna/monomer": "nM",
        "dna/tube_conc": "nM",
        "dna/polymer_tile": "nM",
    }
    outputs = dict(inputs)
    derived_units = {
        "dna/total_tile": "nM",
        "dna/polymer_fraction": "dimensionless",
        "dna/mean_tiles_per_tube": "dimensionless",
        "dna/mean_length_um": "um",
    }
    differentiable = True

    def rhs(self, state: State, params: Params) -> State:
        d_m, d_t, d_p = physics.nanotube_moment_rates(
            state["dna/monomer"],
            state["dna/tube_conc"],
            state["dna/polymer_tile"],
            params["k_nuc_dna"],
            params["n_nuc_dna"],
            params["k_elong"],
            params["c_crit_dna"],
            params["k_join"],
        )
        return {
            "dna/monomer": d_m,
            "dna/tube_conc": d_t,
            "dna/polymer_tile": d_p,
        }

    def timescale(self, state: State, params: Params):
        c_tot = state["dna/monomer"] + state["dna/polymer_tile"]
        rate = params["k_elong"] * (c_tot + params["c_crit_dna"]) + params["k_nuc_dna"]
        return 1.0 / jnp.maximum(rate, 1e-30)

    def derived(self, state: State, params: Params) -> State:
        total = state["dna/monomer"] + state["dna/polymer_tile"]
        mean_tiles = safe_ratio(state["dna/polymer_tile"], state["dna/tube_conc"], 0.0)
        return {
            "dna/total_tile": total,
            "dna/polymer_fraction": safe_ratio(state["dna/polymer_tile"], total, 0.0),
            "dna/mean_tiles_per_tube": mean_tiles,
            "dna/mean_length_um": physics.tiles_to_length_um(
                mean_tiles, params["tile_length"], params["tiles_per_ring"]
            ),
        }
