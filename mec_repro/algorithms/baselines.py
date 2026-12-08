from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List
import numpy as np

from ..config import BPSOConfig, ScenarioConfig
from ..models import EdgeServer, MobileDevice, Task, evaluate_policy
from .assignment import build_assignment
from .resource_allocation import optimal_resource_allocation


@dataclass
class BaselineResult:
    utility: float
    reliability: float
    offload_bits: np.ndarray


def _apply_reliability_penalty(utility: float, reliability: float, sc: ScenarioConfig) -> float:
    if reliability < sc.reliability_threshold:
        return utility - 1000.0 * (sc.reliability_threshold - reliability)
    return utility


def _evaluate_bits(tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], offload_bits: np.ndarray, sc: ScenarioConfig, assignment_mode: str = "original") -> tuple[float, float]:
    assignment = build_assignment(
        tasks=tasks,
        devices=devices,
        servers=servers,
        offload_bits=offload_bits,
        lambda_ref=sc.lambda_ref,
        f_ref_ghz=sc.f_ref_ghz,
        mode=assignment_mode,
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
    return utility, reliability


def _fitness(tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], offload_bits: np.ndarray, sc: ScenarioConfig) -> float:
    utility, reliability = _evaluate_bits(tasks, devices, servers, offload_bits, sc, assignment_mode="original")
    if reliability < sc.reliability_threshold:
        utility -= 1000.0 * (sc.reliability_threshold - reliability)
    return utility


def run_foa(tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], sc: ScenarioConfig) -> BaselineResult:
    bits = np.ones(len(tasks), dtype=int)
    utility, reliability = _evaluate_bits(tasks, devices, servers, bits, sc, assignment_mode="original")
    utility = _apply_reliability_penalty(utility, reliability, sc)
    return BaselineResult(utility=utility, reliability=reliability, offload_bits=bits)


def run_ra(tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], sc: ScenarioConfig, seed: int) -> BaselineResult:
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=len(tasks), endpoint=False).astype(int)
    utility, reliability = _evaluate_bits(tasks, devices, servers, bits, sc, assignment_mode="original")
    utility = _apply_reliability_penalty(utility, reliability, sc)
    return BaselineResult(utility=utility, reliability=reliability, offload_bits=bits)


def run_jtora_surrogate(tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], sc: ScenarioConfig, seed: int, max_rounds: int = 3) -> BaselineResult:
    rng = np.random.default_rng(seed)
    n = len(tasks)
    bits = rng.integers(0, 2, size=n, endpoint=False).astype(int)

    best_bits = bits.copy()
    best_fit = _fitness(tasks, devices, servers, best_bits, sc)

    for _ in range(max_rounds):
        improved = False
        for i in range(n):
            cand = best_bits.copy()
            cand[i] = 1 - cand[i]
            cand_fit = _fitness(tasks, devices, servers, cand, sc)
            if cand_fit > best_fit:
                best_fit = cand_fit
                best_bits = cand
                improved = True
        if not improved:
            break

    utility, reliability = _evaluate_bits(tasks, devices, servers, best_bits, sc, assignment_mode="original")
    utility = _apply_reliability_penalty(utility, reliability, sc)
    return BaselineResult(utility=utility, reliability=reliability, offload_bits=best_bits)


def run_nfa(tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], sc: ScenarioConfig, seed: int, fireflies: int = 16, iterations: int = 25) -> BaselineResult:
    rng = np.random.default_rng(seed)
    n = len(tasks)

    pop = rng.integers(0, 2, size=(fireflies, n), endpoint=False).astype(int)

    def bright(x: np.ndarray) -> float:
        return _fitness(tasks, devices, servers, x, sc)

    brightness = np.array([bright(pop[i]) for i in range(fireflies)], dtype=float)

    for _ in range(iterations):
        for i in range(fireflies):
            for j in range(fireflies):
                if brightness[j] <= brightness[i]:
                    continue

                diff = pop[i] != pop[j]
                step_prob = 0.35
                flip_mask = diff & (rng.random(n) < step_prob)
                new_i = pop[i].copy()
                new_i[flip_mask] = pop[j][flip_mask]

                random_flip_prob = 0.02
                rand_mask = rng.random(n) < random_flip_prob
                new_i[rand_mask] = 1 - new_i[rand_mask]

                new_b = bright(new_i)
                if new_b > brightness[i]:
                    pop[i] = new_i
                    brightness[i] = new_b

    best_idx = int(np.argmax(brightness))
    best_bits = pop[best_idx].copy()
    utility, reliability = _evaluate_bits(tasks, devices, servers, best_bits, sc, assignment_mode="original")
    utility = _apply_reliability_penalty(utility, reliability, sc)
    return BaselineResult(utility=utility, reliability=reliability, offload_bits=best_bits)


def run_modified_method(tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], sc: ScenarioConfig, seed: int) -> BaselineResult:
    from .bpso_offloading import run_bpso

    mode_sc = replace(sc, assignment_mode="ruad")
    result = run_bpso(tasks, devices, servers, mode_sc, BPSOConfig(seed=seed, particles=30, iterations=50))
    utility, reliability = _evaluate_bits(tasks, devices, servers, result.offload_bits, sc, assignment_mode="ruad")
    utility = _apply_reliability_penalty(utility, reliability, sc)
    return BaselineResult(utility=utility, reliability=reliability, offload_bits=result.offload_bits)


def run_original_method(tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], sc: ScenarioConfig, seed: int) -> BaselineResult:
    from .bpso_offloading import run_bpso

    mode_sc = replace(sc, assignment_mode="original")
    result = run_bpso(tasks, devices, servers, mode_sc, BPSOConfig(seed=seed, particles=30, iterations=50))
    utility, reliability = _evaluate_bits(tasks, devices, servers, result.offload_bits, sc, assignment_mode="original")
    utility = _apply_reliability_penalty(utility, reliability, sc)
    return BaselineResult(utility=utility, reliability=reliability, offload_bits=result.offload_bits)


def run_modified_guarded_method(tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], sc: ScenarioConfig, seed: int) -> BaselineResult:
    original = run_original_method(tasks, devices, servers, sc, seed=seed)
    modified = run_modified_method(tasks, devices, servers, sc, seed=seed)

    orig_ok = original.reliability >= sc.reliability_threshold
    mod_ok = modified.reliability >= sc.reliability_threshold

    if mod_ok and not orig_ok:
        return modified
    if orig_ok and not mod_ok:
        return original
    if mod_ok and orig_ok:
        return modified if modified.utility >= original.utility else original

    # both infeasible: keep the one with higher utility (both already penalized by outer optimization)
    return modified if modified.utility >= original.utility else original
