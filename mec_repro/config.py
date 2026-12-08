from dataclasses import dataclass


@dataclass
class ScenarioConfig:
    md_count: int = 20
    es_count: int = 3
    bandwidth_hz: float = 25e6
    noise_watt: float = 1e-13

    es_freq_ghz: tuple[float, ...] = (14.0, 16.0, 18.0)
    md_freq_range_ghz: tuple[float, float] = (1.0, 1.2)
    tx_power_range_watt: tuple[float, float] = (0.1, 0.5)
    channel_gain_range: tuple[float, float] = (1e-4, 6e-4)

    task_data_kb_range: tuple[float, float] = (200.0, 1000.0)
    task_cycles_m_range: tuple[float, float] = (500.0, 2500.0)
    task_vulnerability_range: tuple[float, float] = (0.0, 1.0)

    kappa: float = 5e-27
    bit_error_rate_gamma: float = 1e-3
    reliability_threshold: float = 0.9
    uplink_with_interference: bool = True

    alpha_range: tuple[float, float] = (0.0, 1.0)

    lambda_ref: float = 1e-5
    f_ref_ghz: float = 1.0
    assignment_mode: str = "original"


@dataclass
class BPSOConfig:
    particles: int = 30
    iterations: int = 50
    inertia: float = 0.7
    c1: float = 1.5
    c2: float = 1.5
    seed: int = 42
