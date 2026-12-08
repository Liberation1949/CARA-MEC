from __future__ import annotations

from collections import defaultdict
from typing import Dict, List
import math

from ..models import EdgeServer, MobileDevice, Task


def optimal_resource_allocation(tasks: List[Task], devices: List[MobileDevice], servers: List[EdgeServer], assignment: Dict[int, int]) -> Dict[int, float]:
    by_server: dict[int, list[int]] = defaultdict(list)
    for task_id, server_id in assignment.items():
        by_server[server_id].append(task_id)

    allocation_ghz: Dict[int, float] = {}

    server_freq = {s.id: s.freq_ghz for s in servers}

    for server_id, task_ids in by_server.items():
        denom = 0.0
        for i in task_ids:
            denom += math.sqrt(tasks[i].alpha * devices[i].freq_ghz)
        denom = max(denom, 1e-12)

        Fj = server_freq[server_id]
        for i in task_ids:
            numer = math.sqrt(tasks[i].alpha * devices[i].freq_ghz)
            allocation_ghz[i] = Fj * numer / denom

    return allocation_ghz
