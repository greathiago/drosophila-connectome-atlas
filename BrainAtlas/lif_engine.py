"""
Whole-Brain / Whole-CNS Leaky Integrate-and-Fire (LIF) Simulation Engine
(`BrainAtlas/lif_engine.py`).

Implements the exact Shiu et al. (2024, Nature) whole-brain Drosophila LIF
dynamics using exact analytical linear integration and CSR sparse spike
propagation in pure NumPy (zero Brian2/SciPy runtime dependency).

Reusable across any biological connectome (e.g., FlyWire v783, Male CNS) or
custom directed signed network via `ConnectomeCSR.from_arrays(...)` or
`ConnectomeCSR.from_flywire_parquet(...)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LIFParams:
    """Canonical Shiu et al. (2024, Nature) LIF biophysical parameters."""

    v_rest: float = -52.0       # mV, resting membrane potential
    v_reset: float = -52.0      # mV, post-spike reset potential
    v_thresh: float = -45.0     # mV, spike threshold
    t_mbr: float = 20.0         # ms, membrane time constant
    tau: float = 5.0            # ms, postsynaptic conductance/current decay
    t_rfc: float = 2.2          # ms, absolute refractory period
    t_dly: float = 1.8          # ms, axonal + synaptic conduction delay
    w_syn: float = 0.275        # mV, weight per unit signed synapse
    f_poi: float = 250.0        # Poisson input scaling multiplier


@dataclass
class PoissonStimulus:
    """A population of neurons receiving independent Poisson input impulses."""

    neuron_indices: np.ndarray
    rate_hz: float
    weight_mv: Optional[float] = None  # Defaults to w_syn * w_syn_scale * f_poi
    disable_refractory: bool = True    # Matches Shiu et al. (2024) model.py


@dataclass
class ConnectomeCSR:
    """
    Compressed Sparse Row (CSR) representation of outgoing directed synapses
    for fast event-driven spike propagation.
    """

    n_neurons: int
    indptr: np.ndarray     # int64[n_neurons + 1]
    indices: np.ndarray    # int32[n_edges] (postsynaptic neuron index)
    weights: np.ndarray    # float32[n_edges] (signed synapse count)

    @property
    def n_edges(self) -> int:
        return int(len(self.indices))

    @classmethod
    def from_arrays(
        cls,
        n_neurons: int,
        pre_idx: np.ndarray,
        post_idx: np.ndarray,
        signed_weight: np.ndarray,
    ) -> "ConnectomeCSR":
        """Build CSR outgoing adjacency from arbitrary (pre, post, signed_weight) arrays."""
        pre = np.asarray(pre_idx, dtype=np.int64)
        post = np.asarray(post_idx, dtype=np.int32)
        w = np.asarray(signed_weight, dtype=np.float32)

        if len(pre) != len(post) or len(pre) != len(w):
            raise ValueError("pre_idx, post_idx, and signed_weight must have equal length.")

        valid = (pre >= 0) & (pre < n_neurons) & (post >= 0) & (post < n_neurons) & (w != 0.0)
        if not np.all(valid):
            pre = pre[valid]
            post = post[valid]
            w = w[valid]

        order = np.argsort(pre, kind="mergesort")
        pre_s = pre[order]
        post_s = post[order]
        w_s = w[order]

        counts = np.bincount(pre_s, minlength=n_neurons)
        indptr = np.empty(n_neurons + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])

        return cls(
            n_neurons=int(n_neurons),
            indptr=indptr,
            indices=np.ascontiguousarray(post_s, dtype=np.int32),
            weights=np.ascontiguousarray(w_s, dtype=np.float32),
        )

    @classmethod
    def from_flywire_parquet(
        cls,
        connectivity_parquet: str | Path,
        n_neurons: int,
        cache_npz: Optional[str | Path] = None,
    ) -> "ConnectomeCSR":
        """Load or build CSR cache from FlyWire `Connectivity_783.parquet`."""
        if cache_npz is not None:
            cache_path = Path(cache_npz)
            if cache_path.exists():
                data = np.load(cache_path)
                if int(data["n_neurons"]) == int(n_neurons):
                    return cls(
                        n_neurons=int(data["n_neurons"]),
                        indptr=data["indptr"],
                        indices=data["indices"],
                        weights=data["weights"],
                    )

        con = pd.read_parquet(
            connectivity_parquet,
            columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"],
        )
        csr = cls.from_arrays(
            n_neurons=n_neurons,
            pre_idx=con["Presynaptic_Index"].to_numpy(dtype=np.int64, copy=False),
            post_idx=con["Postsynaptic_Index"].to_numpy(dtype=np.int32, copy=False),
            signed_weight=con["Excitatory x Connectivity"].to_numpy(dtype=np.float32, copy=False),
        )

        if cache_npz is not None:
            cache_path = Path(cache_npz)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache_path,
                n_neurons=np.int64(csr.n_neurons),
                indptr=csr.indptr,
                indices=csr.indices,
                weights=csr.weights,
            )
        return csr


@dataclass
class SimulationResult:
    """Per-trial simulation summary arrays."""

    duration_ms: float
    dt_ms: float
    bin_ms: float
    seed: int
    wall_time_s: float
    total_spikes: int
    spike_counts_per_neuron: np.ndarray      # int32[N]
    region_bin_spikes: Optional[np.ndarray]  # int32[n_regions, n_bins] if region_idx provided


class WholeBrainLIFSimulator:
    """
    Exact linear-integration whole-brain LIF simulator with delayed CSR synaptic
    propagation, synaptic scaling, and causal presynaptic silencing.
    """

    def __init__(
        self,
        connectome: ConnectomeCSR,
        params: Optional[LIFParams] = None,
    ) -> None:
        self.connectome = connectome
        self.params = params or LIFParams()

    def run_trial(
        self,
        stimuli: Sequence[PoissonStimulus],
        duration_ms: float = 500.0,
        dt_ms: float = 0.2,
        bin_ms: float = 2.0,
        seed: int = 101,
        w_syn_scale: float = 1.0,
        silenced_mask: Optional[np.ndarray] = None,
        neuron_region_idx: Optional[np.ndarray] = None,
        n_regions: int = 0,
    ) -> SimulationResult:
        """
        Simulate a single stochastic trial for `duration_ms` at step `dt_ms`.

        Exact linear analytical integration of Shiu et al. (2024):
          dv/dt = (v_rest - v + g) / t_mbr
          dg/dt = -g / tau
        gives:
          decay_v = exp(-dt / t_mbr)
          decay_g = exp(-dt / tau)
          c_vg    = (tau / (t_mbr - tau)) * (decay_v - decay_g)
          v(t+dt) = v_rest + (v(t) - v_rest) * decay_v + g(t) * c_vg
          g(t+dt) = g(t) * decay_g
        """
        t0 = time.perf_counter()
        p = self.params
        n = self.connectome.n_neurons
        indptr = self.connectome.indptr
        indices = self.connectome.indices
        weights = self.connectome.weights

        n_steps = int(round(duration_ms / dt_ms))
        delay_steps = max(1, int(round(p.t_dly / dt_ms)))
        rfc_steps = max(0, int(round(p.t_rfc / dt_ms)))
        steps_per_bin = max(1, int(round(bin_ms / dt_ms)))
        n_bins = int(np.ceil(n_steps / steps_per_bin))

        # Exact analytical integration coefficients
        decay_v = np.float32(np.exp(-dt_ms / p.t_mbr))
        decay_g = np.float32(np.exp(-dt_ms / p.tau))
        c_vg = np.float32((p.tau / (p.t_mbr - p.tau)) * (np.exp(-dt_ms / p.t_mbr) - np.exp(-dt_ms / p.tau)))

        v_rest = np.float32(p.v_rest)
        v_reset = np.float32(p.v_reset)
        v_thresh = np.float32(p.v_thresh)
        eff_w_syn = np.float32(p.w_syn * w_syn_scale)

        # State vectors
        v = np.full(n, v_rest, dtype=np.float32)
        g = np.zeros(n, dtype=np.float32)
        rfc_rem = np.zeros(n, dtype=np.int16)

        # Per-neuron refractory duration (Poisson targets with disable_refractory=True get 0)
        neuron_rfc_steps = np.full(n, rfc_steps, dtype=np.int16)

        # Prepare Poisson stimulus descriptors
        stim_specs: List[Tuple[np.ndarray, float, np.float32]] = []
        for st in stimuli:
            idx_arr = np.asarray(st.neuron_indices, dtype=np.int32)
            if len(idx_arr) == 0 or st.rate_hz <= 0.0:
                continue
            p_fire = float(st.rate_hz) * (dt_ms * 1e-3)
            w_mv = (
                np.float32(st.weight_mv)
                if st.weight_mv is not None
                else np.float32(p.w_syn * w_syn_scale * p.f_poi)
            )
            if st.disable_refractory:
                neuron_rfc_steps[idx_arr] = 0
            stim_specs.append((idx_arr, p_fire, w_mv))

        # Silenced mask (outgoing synaptic transmission disabled; internal voltage intact)
        silenced: Optional[np.ndarray] = None
        if silenced_mask is not None:
            silenced = np.asarray(silenced_mask, dtype=bool)
            if len(silenced) != n:
                raise ValueError(f"silenced_mask length ({len(silenced)}) != n_neurons ({n}).")

        # Delay ring buffer storing arrays of spiking presynaptic indices
        ring_len = delay_steps + 1
        delay_ring: List[Optional[np.ndarray]] = [None] * ring_len

        # Recording buffers
        spike_counts = np.zeros(n, dtype=np.int32)
        record_regions = neuron_region_idx is not None and n_regions > 0
        region_bin_spikes = (
            np.zeros((n_regions, n_bins), dtype=np.int32) if record_regions else None
        )
        reg_idx_arr = np.asarray(neuron_region_idx, dtype=np.int32) if record_regions else None

        rng = np.random.default_rng(seed)

        for step in range(n_steps):
            ring_slot = step % ring_len

            # 1. Deliver delayed presynaptic spikes scheduled for this step
            arriving = delay_ring[ring_slot]
            if arriving is not None:
                delay_ring[ring_slot] = None
                if silenced is not None:
                    arriving = arriving[~silenced[arriving]]
                if len(arriving) > 0:
                    starts = indptr[arriving]
                    ends = indptr[arriving + 1]
                    lengths = ends - starts
                    total_edges = int(lengths.sum())
                    if total_edges > 0:
                        if len(arriving) <= 8:
                            for s, e in zip(starts, ends):
                                if e > s:
                                    np.add.at(g, indices[s:e], eff_w_syn * weights[s:e])
                        else:
                            # Fast vectorized gather + bincount accumulation
                            dst_list = [indices[s:e] for s, e in zip(starts, ends) if e > s]
                            w_list = [weights[s:e] for s, e in zip(starts, ends) if e > s]
                            all_dst = np.concatenate(dst_list)
                            all_w = np.concatenate(w_list)
                            dg = np.bincount(all_dst, weights=all_w, minlength=n)
                            g += (dg * float(eff_w_syn)).astype(np.float32)

            # 2. Exact linear integration for non-refractory neurons
            active = rfc_rem == 0
            v_act = v[active]
            g_act = g[active]
            v[active] = v_rest + (v_act - v_rest) * decay_v + g_act * c_vg
            g[active] = g_act * decay_g

            # 3. Apply external Poisson inputs directly to v (matching Shiu et al. 2024)
            for idx_arr, p_fire, w_mv in stim_specs:
                if p_fire < 0.05:
                    # Bernoulli approximation for small p_fire (exact for p*dt << 1)
                    fired = rng.random(len(idx_arr)) < p_fire
                    if np.any(fired):
                        v[idx_arr[fired]] += w_mv
                else:
                    k_imp = rng.poisson(p_fire, size=len(idx_arr))
                    hit = k_imp > 0
                    if np.any(hit):
                        v[idx_arr[hit]] += (k_imp[hit].astype(np.float32) * w_mv)

            # 4. Decrement existing refractory counters before applying new spikes
            in_rfc = ~active
            if np.any(in_rfc):
                rfc_rem[in_rfc] -= 1

            # 5. Threshold crossing & reset (only non-refractory neurons can spike)
            spiked_mask = active & (v > v_thresh)
            if np.any(spiked_mask):
                spiked_idx = np.nonzero(spiked_mask)[0].astype(np.int32)
                v[spiked_idx] = v_reset
                g[spiked_idx] = np.float32(0.0)
                rfc_rem[spiked_idx] = neuron_rfc_steps[spiked_idx]

                # Schedule synaptic delivery after delay_steps
                deliver_slot = (step + delay_steps) % ring_len
                if delay_ring[deliver_slot] is None:
                    delay_ring[deliver_slot] = spiked_idx
                else:
                    delay_ring[deliver_slot] = np.concatenate([delay_ring[deliver_slot], spiked_idx])

                # Record spikes
                spike_counts[spiked_idx] += 1
                if record_regions and region_bin_spikes is not None and reg_idx_arr is not None:
                    b = min(step // steps_per_bin, n_bins - 1)
                    sp_regs = reg_idx_arr[spiked_idx]
                    valid_regs = sp_regs[sp_regs >= 0]
                    if len(valid_regs) > 0:
                        reg_counts = np.bincount(valid_regs, minlength=n_regions)
                        region_bin_spikes[:, b] += reg_counts

        wall_s = time.perf_counter() - t0
        return SimulationResult(
            duration_ms=float(duration_ms),
            dt_ms=float(dt_ms),
            bin_ms=float(bin_ms),
            seed=int(seed),
            wall_time_s=round(wall_s, 4),
            total_spikes=int(spike_counts.sum()),
            spike_counts_per_neuron=spike_counts,
            region_bin_spikes=region_bin_spikes,
        )
