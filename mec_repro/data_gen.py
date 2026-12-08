from __future__ import annotations

from typing import List, Tuple
import numpy as np

from .config import ScenarioConfig
from .models import EdgeServer, MobileDevice, Task


def generate_system(config: ScenarioConfig, seed: int | None = None) -> Tuple[List[Task], List[MobileDevice], List[EdgeServer]]:
    rng = np.random.default_rng(seed)

    tasks: List[Task] = []
    devices: List[MobileDevice] = []
    servers: List[EdgeServer] = []

    for j in range(config.es_count):
        servers.append(EdgeServer(id=j, freq_ghz=config.es_freq_ghz[j]))

    for i in range(config.md_count):
        alpha = float(rng.uniform(config.alpha_range[0], config.alpha_range[1]))
        task = Task(
            id=i,
            data_kb=float(rng.uniform(config.task_data_kb_range[0], config.task_data_kb_range[1])),
            cycles_m=float(rng.uniform(config.task_cycles_m_range[0], config.task_cycles_m_range[1])),
            vulnerability=float(rng.uniform(config.task_vulnerability_range[0], config.task_vulnerability_range[1])),
            alpha=alpha,
        )
        tasks.append(task)

        dev = MobileDevice(
            id=i,
            freq_ghz=float(rng.uniform(config.md_freq_range_ghz[0], config.md_freq_range_ghz[1])),
            tx_power_watt=float(rng.uniform(config.tx_power_range_watt[0], config.tx_power_range_watt[1])),
            channel_gain=float(rng.uniform(config.channel_gain_range[0], config.channel_gain_range[1])),
        )
        devices.append(dev)

    return tasks, devices, servers
