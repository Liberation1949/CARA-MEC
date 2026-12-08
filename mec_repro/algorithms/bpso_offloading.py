from __future__ import annotations

from dataclasses import dataclass
from typing import List
import numpy as np

from ..config import BPSOConfig, ScenarioConfig
from ..models import EdgeServer, MobileDevice, Task, evaluate_policy
from .assignment import build_assignment
from .resource_allocation import optimal_resource_allocation


@dataclass
class BPSOResult:
    offload_bits: np.ndarray
    best_utility: float
    best_reliability: float


def _transfer_v_shape(v: np.ndarray) -> np.ndarray:
    return (v ** 2) / (1.0 + v ** 2)


def _fitness(offload_bits: np.ndarray, tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], sc: ScenarioConfig) -> tuple[float, float]:
    assignment = build_assignment(
        tasks=tasks,
        devices=devices,
        servers=servers,
        offload_bits=offload_bits,
        lambda_ref=sc.lambda_ref,
        f_ref_ghz=sc.f_ref_ghz,
        mode=sc.assignment_mode,
    )
    allocation = optimal_resource_allocation(tasks, devices, servers, assignment)

    utility, reliability = evaluate_policy(
        tasks=tasks,
        devices=devices,
        servers=servers,
        offload_bits=offload_bits,
        assignment=assignment,
        allocation_ghz=allocation,
        bandwidth_hz=sc.bandwidth_hz,
        noise_watt=sc.noise_watt,
        gamma=sc.bit_error_rate_gamma,
        kappa=sc.kappa,
        lambda_ref=sc.lambda_ref,
        f_ref_ghz=sc.f_ref_ghz,
        include_interference=sc.uplink_with_interference,
    )

    if reliability < sc.reliability_threshold:
        utility -= 1000.0 * (sc.reliability_threshold - reliability)

    return utility, reliability


def run_bpso(tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], sc: ScenarioConfig, bc: BPSOConfig) -> BPSOResult:
    rng = np.random.default_rng(bc.seed)
    n = len(tasks)
    k = bc.particles

    positions = rng.integers(0, 2, size=(k, n), endpoint=False).astype(int)
    velocities = rng.normal(0, 1, size=(k, n))

    pbest = positions.copy()
    pbest_fit = np.full(k, -1e18)
    pbest_rel = np.zeros(k)

    gbest = positions[0].copy()
    gbest_fit = -1e18
    gbest_rel = 0.0

    for pi in range(k):
        fit, rel = _fitness(positions[pi], tasks, devices, servers, sc)
        pbest_fit[pi] = fit
        pbest_rel[pi] = rel
        if fit > gbest_fit:
            gbest_fit = fit
            gbest_rel = rel
            gbest = positions[pi].copy()

    for _ in range(bc.iterations):
        for pi in range(k):
            r1 = rng.random(n)
            r2 = rng.random(n)
            velocities[pi] = (
                bc.inertia * velocities[pi]
                + bc.c1 * r1 * (pbest[pi] - positions[pi])
                + bc.c2 * r2 * (gbest - positions[pi])
            )

            prob = _transfer_v_shape(velocities[pi])
            rand = rng.random(n)
            positions[pi] = (rand < prob).astype(int)

            fit, rel = _fitness(positions[pi], tasks, devices, servers, sc)

            if fit > pbest_fit[pi]:
                pbest[pi] = positions[pi].copy()
                pbest_fit[pi] = fit
                pbest_rel[pi] = rel

            if fit > gbest_fit:
                gbest = positions[pi].copy()
                gbest_fit = fit
                gbest_rel = rel

    return BPSOResult(offload_bits=gbest, best_utility=float(gbest_fit), best_reliability=float(gbest_rel))
