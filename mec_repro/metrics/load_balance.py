from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List

from ..models import EdgeServer, Task


@dataclass(frozen=True)
class LoadMetrics:
    raw_loads_mcycles: Dict[int, float]
    normalized_loads_s: Dict[int, float]
    imbalance_index: float


def compute_server_raw_loads(
    tasks: List[Task],
    servers: List[EdgeServer],
    assignment: Dict[int, int],
) -> Dict[int, float]:
    raw_loads = {server.id: 0.0 for server in servers}
    for task_id, server_id in assignment.items():
        raw_loads.setdefault(server_id, 0.0)
        raw_loads[server_id] += tasks[task_id].cycles_m
    return raw_loads


def compute_server_normalized_loads(
    raw_loads_mcycles: Dict[int, float],
    servers: List[EdgeServer],
) -> Dict[int, float]:
    normalized_loads: Dict[int, float] = {}
    for server in servers:
        capacity_mcycles_per_s = 1000.0 * server.freq_ghz
        normalized_loads[server.id] = raw_loads_mcycles.get(server.id, 0.0) / max(capacity_mcycles_per_s, 1e-12)
    return normalized_loads


def compute_load_imbalance_index(normalized_loads_s: Dict[int, float], eps: float = 1e-12) -> float:
    values = list(normalized_loads_s.values())
    if not values:
        return 0.0

    avg_load = sum(values) / len(values)
    variance = sum((load - avg_load) ** 2 for load in values) / len(values)
    return math.sqrt(variance) / (avg_load + eps)


def compute_assignment_load_metrics(
    tasks: List[Task],
    servers: List[EdgeServer],
    assignment: Dict[int, int],
    eps: float = 1e-12,
) -> LoadMetrics:
    raw_loads = compute_server_raw_loads(tasks, servers, assignment)
    normalized_loads = compute_server_normalized_loads(raw_loads, servers)
    imbalance_index = compute_load_imbalance_index(normalized_loads, eps=eps)
    return LoadMetrics(
        raw_loads_mcycles=raw_loads,
        normalized_loads_s=normalized_loads,
        imbalance_index=imbalance_index,
    )
