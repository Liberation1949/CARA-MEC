from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List

import numpy as np


@dataclass
class Task:
    id: int
    data_kb: float
    cycles_m: float
    vulnerability: float
    alpha: float


@dataclass
class MobileDevice:
    id: int
    freq_ghz: float
    tx_power_watt: float
    channel_gain: float


@dataclass
class EdgeServer:
    id: int
    freq_ghz: float


def ghz_to_hz(freq_ghz: float) -> float:
    return freq_ghz * 1e9


def mega_cycles_to_cycles(cycles_m: float) -> float:
    return cycles_m * 1e6


def kb_to_bits(data_kb: float) -> float:
    return data_kb * 1024.0 * 8.0


def fault_rate(freq_ghz: float, lambda_ref: float, f_ref_ghz: float) -> float:
    freq_ghz = max(freq_ghz, 1e-9)
    return lambda_ref * (f_ref_ghz / freq_ghz)


def uplink_rate_bps(
    md_idx: int,
    offload_indices: np.ndarray,
    devices: List[MobileDevice],
    bandwidth_hz: float,
    noise_watt: float,
    include_interference: bool = True,
) -> float:
    n = max(int(offload_indices.sum()), 1)
    bandwidth_per_md = bandwidth_hz / n
    i = md_idx
    signal = devices[i].tx_power_watt * devices[i].channel_gain

    interference = 0.0
    if include_interference:
        for k, is_off in enumerate(offload_indices):
            if not is_off or k == i:
                continue
            interference += devices[k].tx_power_watt * devices[k].channel_gain

    sinr = signal / max(noise_watt + interference, 1e-20)
    return bandwidth_per_md * math.log2(1.0 + sinr)


def local_latency(task: Task, device: MobileDevice) -> float:
    c = mega_cycles_to_cycles(task.cycles_m)
    f = ghz_to_hz(device.freq_ghz)
    return c / f


def local_energy(task: Task, device: MobileDevice, kappa: float) -> float:
    c = mega_cycles_to_cycles(task.cycles_m)
    f = ghz_to_hz(device.freq_ghz)
    return kappa * (f ** 2) * c


def offload_transmission_latency(
    task: Task,
    md_idx: int,
    offload_indices: np.ndarray,
    devices: List[MobileDevice],
    bandwidth_hz: float,
    noise_watt: float,
    include_interference: bool = True,
) -> float:
    d_bits = kb_to_bits(task.data_kb)
    rate = uplink_rate_bps(md_idx, offload_indices, devices, bandwidth_hz, noise_watt, include_interference)
    return d_bits / max(rate, 1e-12)


def offload_execution_latency(task: Task, allocated_freq_ghz: float) -> float:
    c = mega_cycles_to_cycles(task.cycles_m)
    f = ghz_to_hz(allocated_freq_ghz)
    return c / max(f, 1e-12)


def transmission_energy(task: Task, tx_power_watt: float, trans_latency: float) -> float:
    return tx_power_watt * trans_latency


def transmission_reliability(trans_latency: float, gamma: float) -> float:
    return math.exp(-gamma * trans_latency)


def execution_reliability(task: Task, exec_freq_ghz: float, lambda_ref: float, f_ref_ghz: float) -> float:
    c = mega_cycles_to_cycles(task.cycles_m)
    f_hz = ghz_to_hz(exec_freq_ghz)
    lam = fault_rate(exec_freq_ghz, lambda_ref=lambda_ref, f_ref_ghz=f_ref_ghz)
    return math.exp(-lam * task.vulnerability * (c / max(f_hz, 1e-12)))


def utility_for_task(task: Task, device: MobileDevice, offloaded: bool, offload_latency_s: float, trans_energy_j: float, kappa: float) -> float:
    if not offloaded:
        return 0.0

    t_loc = local_latency(task, device)
    e_loc = local_energy(task, device, kappa)
    alpha = task.alpha
    beta = 1.0 - alpha

    return alpha * ((t_loc - offload_latency_s) / max(t_loc, 1e-12)) + beta * ((e_loc - trans_energy_j) / max(e_loc, 1e-12))


def evaluate_policy(
    tasks: List[Task],
    devices: List[MobileDevice],
    servers: List[EdgeServer],
    offload_bits: np.ndarray,
    assignment: Dict[int, int],
    allocation_ghz: Dict[int, float],
    bandwidth_hz: float,
    noise_watt: float,
    gamma: float,
    kappa: float,
    lambda_ref: float,
    f_ref_ghz: float,
    include_interference: bool = True,
) -> tuple[float, float]:
    total_utility = 0.0
    system_reliability = 1.0

    for i, task in enumerate(tasks):
        dev = devices[i]
        if offload_bits[i] == 0:
            r_exe = execution_reliability(task, dev.freq_ghz, lambda_ref=lambda_ref, f_ref_ghz=f_ref_ghz)
            system_reliability *= r_exe
            continue

        t_trans = offload_transmission_latency(
            task,
            i,
            offload_bits,
            devices,
            bandwidth_hz=bandwidth_hz,
            noise_watt=noise_watt,
            include_interference=include_interference,
        )
        alloc_freq = allocation_ghz[i]
        t_exe = offload_execution_latency(task, alloc_freq)
        t_off = t_trans + t_exe
        e_trans = transmission_energy(task, dev.tx_power_watt, t_trans)

        total_utility += utility_for_task(task, dev, True, t_off, e_trans, kappa)

        r_trans = transmission_reliability(t_trans, gamma=gamma)
        r_exe_off = execution_reliability(task, alloc_freq, lambda_ref=lambda_ref, f_ref_ghz=f_ref_ghz)
        system_reliability *= r_trans * r_exe_off

    return total_utility, system_reliability
