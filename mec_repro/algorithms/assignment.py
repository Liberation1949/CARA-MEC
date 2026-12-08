from __future__ import annotations

import math
from typing import Dict, List
import numpy as np

from ..models import MobileDevice
from ..models import EdgeServer, Task, fault_rate


def server_vulnerability_index(server: EdgeServer, lambda_ref: float, f_ref_ghz: float) -> float:
    lam = fault_rate(server.freq_ghz, lambda_ref=lambda_ref, f_ref_ghz=f_ref_ghz)
    return lam / max(server.freq_ghz, 1e-12)


def task_vulnerability_index(task: Task) -> float:
    return task.vulnerability * task.cycles_m


def reliability_aware_assignment(tasks: List[Task], servers: List[EdgeServer], offload_bits: np.ndarray, lambda_ref: float, f_ref_ghz: float) -> Dict[int, int]:
    assignment: Dict[int, int] = {}
    offloaded_task_ids = [i for i, x in enumerate(offload_bits) if x == 1]
    if not offloaded_task_ids:
        return assignment

    sorted_tasks = sorted(offloaded_task_ids, key=lambda idx: task_vulnerability_index(tasks[idx]), reverse=True)
    sorted_servers = sorted(servers, key=lambda s: server_vulnerability_index(s, lambda_ref=lambda_ref, f_ref_ghz=f_ref_ghz))

    for rank, task_id in enumerate(sorted_tasks):
        server = sorted_servers[rank % len(sorted_servers)]
        assignment[task_id] = server.id

    return assignment


def round_robin_assignment(tasks: List[Task], servers: List[EdgeServer], offload_bits: np.ndarray) -> Dict[int, int]:
    assignment: Dict[int, int] = {}
    offloaded_task_ids = [i for i, x in enumerate(offload_bits) if x == 1]
    if not offloaded_task_ids:
        return assignment

    server_ids = [server.id for server in servers]
    for rank, task_id in enumerate(offloaded_task_ids):
        assignment[task_id] = server_ids[rank % len(server_ids)]

    return assignment


def capacity_aware_reliability_assignment(
    tasks: List[Task],
    servers: List[EdgeServer],
    offload_bits: np.ndarray,
    lambda_ref: float,
    f_ref_ghz: float,
    reliability_weight: float = 0.01,
) -> Dict[int, int]:
    assignment: Dict[int, int] = {}
    offloaded_task_ids = [i for i, x in enumerate(offload_bits) if x == 1]
    if not offloaded_task_ids:
        return assignment

    server_ids = [server.id for server in servers]
    capacity_by_server = {server.id: 1000.0 * server.freq_ghz for server in servers}
    risk_by_server = {
        server.id: server_vulnerability_index(server, lambda_ref=lambda_ref, f_ref_ghz=f_ref_ghz)
        for server in servers
    }
    max_risk = max(risk_by_server.values()) if risk_by_server else 1.0
    max_risk = max(max_risk, 1e-12)

    raw_load_by_server = {server.id: 0.0 for server in servers}
    norm_load_by_server = {server.id: 0.0 for server in servers}
    sum_norm_load = 0.0
    sumsq_norm_load = 0.0
    sorted_task_ids = sorted(
        offloaded_task_ids,
        key=lambda idx: (
            -task_vulnerability_index(tasks[idx]),
            -tasks[idx].cycles_m,
            tasks[idx].id,
        ),
    )

    eps = 1e-12

    def projected_imbalance(candidate_sid: int, task_cycles_m: float) -> float:
        delta = task_cycles_m / max(capacity_by_server[candidate_sid], eps)
        current_load = norm_load_by_server[candidate_sid]
        next_sum = sum_norm_load + delta
        next_sumsq = sumsq_norm_load + 2.0 * current_load * delta + delta * delta
        avg_load = next_sum / len(server_ids)
        variance = max((next_sumsq / len(server_ids)) - (avg_load ** 2), 0.0)
        return math.sqrt(variance) / (avg_load + eps)

    for task_id in sorted_task_ids:
        task = tasks[task_id]
        best_sid = None
        best_score = None

        for sid in server_ids:
            load_imbalance_cost = projected_imbalance(sid, task.cycles_m)
            reliability_cost = (risk_by_server[sid] / max_risk) * task.vulnerability
            score = load_imbalance_cost + reliability_weight * reliability_cost

            if best_score is None or score < best_score - eps:
                best_sid = sid
                best_score = score
            elif abs(score - best_score) <= eps:
                assert best_sid is not None
                cur_load = raw_load_by_server[sid] / max(capacity_by_server[sid], eps)
                best_load = raw_load_by_server[best_sid] / max(capacity_by_server[best_sid], eps)
                cur_risk = risk_by_server[sid]
                best_risk = risk_by_server[best_sid]
                cur_capacity = capacity_by_server[sid]
                best_capacity = capacity_by_server[best_sid]

                if cur_load < best_load - eps:
                    best_sid = sid
                elif abs(cur_load - best_load) <= eps:
                    if cur_risk < best_risk - eps:
                        best_sid = sid
                    elif abs(cur_risk - best_risk) <= eps:
                        if cur_capacity > best_capacity + eps:
                            best_sid = sid
                        elif abs(cur_capacity - best_capacity) <= eps and sid < best_sid:
                            best_sid = sid

        assert best_sid is not None
        assignment[task_id] = best_sid
        raw_load_by_server[best_sid] += task.cycles_m
        load_delta = task.cycles_m / max(capacity_by_server[best_sid], eps)
        old_norm_load = norm_load_by_server[best_sid]
        norm_load_by_server[best_sid] = old_norm_load + load_delta
        sum_norm_load += load_delta
        sumsq_norm_load += 2.0 * old_norm_load * load_delta + load_delta * load_delta

    return assignment


def _task_u(task: Task) -> float:
    return task.vulnerability * task.cycles_m


def _task_g(task: Task, device: MobileDevice, eps: float = 1e-12) -> float:
    return math.sqrt(max(task.alpha * device.freq_ghz, eps))


def _sorted_task_ids(tasks: List[Task], devices: List[MobileDevice], task_ids: List[int]) -> List[int]:
    return sorted(
        task_ids,
        key=lambda idx: (
            -_task_u(tasks[idx]),
            -_task_g(tasks[idx], devices[idx]),
            tasks[idx].id,
        ),
    )


def reliability_utility_aware_assignment_deterministic(tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], offload_bits: np.ndarray, lambda_ref: float, f_ref_ghz: float, refinement_passes: int = 2) -> Dict[int, int]:
    assignment: Dict[int, int] = {}
    offloaded_task_ids = [i for i, x in enumerate(offload_bits) if x == 1]
    if not offloaded_task_ids:
        return assignment

    y_by_server_id: Dict[int, float] = {
        s.id: server_vulnerability_index(s, lambda_ref=lambda_ref, f_ref_ghz=f_ref_ghz)
        for s in servers
    }
    f_by_server_id: Dict[int, float] = {s.id: s.freq_ghz for s in servers}
    server_ids = sorted([s.id for s in servers])

    u_by_task: Dict[int, float] = {i: _task_u(tasks[i]) for i in offloaded_task_ids}
    g_by_task: Dict[int, float] = {i: _task_g(tasks[i], devices[i]) for i in offloaded_task_ids}

    z_total = sum(u_by_task.values())
    g_total = sum(g_by_task.values())
    y_max = max(y_by_server_id.values())
    f_min = min(f_by_server_id.values())

    eps = 1e-12
    z_norm = max(z_total * z_total, eps)
    g_norm = max(g_total * g_total, eps)
    y_norm = max(y_max, eps)

    z_by_server: Dict[int, float] = {sid: 0.0 for sid in server_ids}
    q_by_server: Dict[int, float] = {sid: 0.0 for sid in server_ids}

    sorted_task_ids = _sorted_task_ids(tasks, devices, offloaded_task_ids)

    for task_id in sorted_task_ids:
        ui = u_by_task[task_id]
        gi = g_by_task[task_id]

        best_sid = None
        best_score = None

        for sid in server_ids:
            z_now = z_by_server[sid]
            q_now = q_by_server[sid]

            d_rel = y_by_server_id[sid] * (((z_now + ui) ** 2) - (z_now ** 2)) / (y_norm * z_norm)
            d_util = f_min * ((((q_now + gi) ** 2) - (q_now ** 2)) / max(f_by_server_id[sid], eps)) / g_norm
            score = d_rel + d_util

            if best_score is None or score < best_score - eps:
                best_score = score
                best_sid = sid
            elif abs(score - best_score) <= eps:
                assert best_sid is not None
                y_cur = y_by_server_id[sid]
                y_best = y_by_server_id[best_sid]
                f_cur = f_by_server_id[sid]
                f_best = f_by_server_id[best_sid]

                if y_cur < y_best - eps:
                    best_sid = sid
                elif abs(y_cur - y_best) <= eps:
                    if f_cur > f_best + eps:
                        best_sid = sid
                    elif abs(f_cur - f_best) <= eps and sid < best_sid:
                        best_sid = sid

        assert best_sid is not None
        assignment[task_id] = best_sid
        z_by_server[best_sid] += ui
        q_by_server[best_sid] += gi

    for _ in range(refinement_passes):
        changed = False

        for task_id in sorted_task_ids:
            from_sid = assignment[task_id]
            ui = u_by_task[task_id]
            gi = g_by_task[task_id]

            best_delta = 0.0
            best_to_sid = from_sid

            for to_sid in server_ids:
                if to_sid == from_sid:
                    continue

                za = z_by_server[from_sid]
                zb = z_by_server[to_sid]
                qa = q_by_server[from_sid]
                qb = q_by_server[to_sid]

                d_rel = (
                    y_by_server_id[from_sid] * (((za - ui) ** 2) - (za ** 2))
                    + y_by_server_id[to_sid] * (((zb + ui) ** 2) - (zb ** 2))
                ) / (y_norm * z_norm)

                d_util = (f_min / g_norm) * (
                    (((qa - gi) ** 2) - (qa ** 2)) / max(f_by_server_id[from_sid], eps)
                    + (((qb + gi) ** 2) - (qb ** 2)) / max(f_by_server_id[to_sid], eps)
                )

                delta = d_rel + d_util

                if delta < best_delta - eps:
                    best_delta = delta
                    best_to_sid = to_sid
                elif abs(delta - best_delta) <= eps and best_to_sid != from_sid:
                    y_cur = y_by_server_id[to_sid]
                    y_best = y_by_server_id[best_to_sid]
                    f_cur = f_by_server_id[to_sid]
                    f_best = f_by_server_id[best_to_sid]

                    if y_cur < y_best - eps:
                        best_to_sid = to_sid
                    elif abs(y_cur - y_best) <= eps:
                        if f_cur > f_best + eps:
                            best_to_sid = to_sid
                        elif abs(f_cur - f_best) <= eps and to_sid < best_to_sid:
                            best_to_sid = to_sid

            if best_to_sid != from_sid:
                assignment[task_id] = best_to_sid
                z_by_server[from_sid] -= ui
                q_by_server[from_sid] -= gi
                z_by_server[best_to_sid] += ui
                q_by_server[best_to_sid] += gi
                changed = True

        if not changed:
            break

    return assignment


def build_assignment(tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], offload_bits: np.ndarray, lambda_ref: float, f_ref_ghz: float, mode: str) -> Dict[int, int]:
    if mode == "rr":
        return round_robin_assignment(
            tasks=tasks,
            servers=servers,
            offload_bits=offload_bits,
        )

    if mode == "cara":
        return capacity_aware_reliability_assignment(
            tasks=tasks,
            servers=servers,
            offload_bits=offload_bits,
            lambda_ref=lambda_ref,
            f_ref_ghz=f_ref_ghz,
        )

    if mode == "ruad":
        return reliability_utility_aware_assignment_deterministic(
            tasks=tasks,
            devices=devices,
            servers=servers,
            offload_bits=offload_bits,
            lambda_ref=lambda_ref,
            f_ref_ghz=f_ref_ghz,
            refinement_passes=2,
        )

    return reliability_aware_assignment(
        tasks=tasks,
        servers=servers,
        offload_bits=offload_bits,
        lambda_ref=lambda_ref,
        f_ref_ghz=f_ref_ghz,
    )
