"""Self-contained smoke test for the CARA-MEC reproducibility artifact."""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mec_repro.config import BPSOConfig, ScenarioConfig
from mec_repro.data_gen import generate_system
from mec_repro.models import evaluate_policy
from mec_repro.algorithms import (
    build_assignment,
    optimal_resource_allocation,
    run_bpso,
    run_jtora_surrogate,
    run_modified_method,
    run_nfa,
    run_original_method,
)
from mec_repro.metrics import compute_assignment_load_metrics


def _run_cmd(cmd: list[str], cwd: Path) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_core_apis_and_determinism() -> None:
    sc = ScenarioConfig(
        md_count=20,
        es_count=3,
        es_freq_ghz=(6.0, 12.0, 24.0),
        uplink_with_interference=False,
    )
    tasks_a, devices_a, servers_a = generate_system(sc, seed=1234)
    tasks_b, devices_b, servers_b = generate_system(sc, seed=1234)
    assert tasks_a == tasks_b and devices_a == devices_b and servers_a == servers_b

    offload_bits = np.ones(sc.md_count, dtype=int)
    assignments = {}
    for mode in ("rr", "cara", "ruad", "original"):
        asg = build_assignment(
            tasks=tasks_a,
            devices=devices_a,
            servers=servers_a,
            offload_bits=offload_bits,
            lambda_ref=sc.lambda_ref,
            f_ref_ghz=sc.f_ref_ghz,
            mode=mode,
        )
        assert len(asg) == sc.md_count
        alloc = optimal_resource_allocation(tasks_a, devices_a, servers_a, asg)
        assert len(alloc) == sc.md_count
        assert all(math.isfinite(v) and v > 0.0 for v in alloc.values())
        util, rel = evaluate_policy(
            tasks=tasks_a,
            devices=devices_a,
            servers=servers_a,
            offload_bits=offload_bits,
            assignment=asg,
            allocation_ghz=alloc,
            bandwidth_hz=sc.bandwidth_hz,
            noise_watt=sc.noise_watt,
            gamma=sc.bit_error_rate_gamma,
            kappa=sc.kappa,
            lambda_ref=sc.lambda_ref,
            f_ref_ghz=sc.f_ref_ghz,
            include_interference=sc.uplink_with_interference,
        )
        assert math.isfinite(util) and 0.0 < rel <= 1.0
        assignments[mode] = asg

    # Determinism check for CARA assignment
    cara_repeat = build_assignment(
        tasks=tasks_a,
        devices=devices_a,
        servers=servers_a,
        offload_bits=offload_bits,
        lambda_ref=sc.lambda_ref,
        f_ref_ghz=sc.f_ref_ghz,
        mode="cara",
    )
    assert cara_repeat == assignments["cara"]

    # On heterogeneous servers, CARA should achieve <= RR normalized load imbalance
    rr_metrics = compute_assignment_load_metrics(tasks_a, servers_a, assignments["rr"])
    cara_metrics = compute_assignment_load_metrics(tasks_a, servers_a, assignments["cara"])
    assert cara_metrics.imbalance_index <= rr_metrics.imbalance_index + 1e-12, (
        f"Expected CARA imbalance <= RR imbalance, got CARA={cara_metrics.imbalance_index} vs RR={rr_metrics.imbalance_index}"
    )

    # Core BPSO + baseline runners on a tiny 10-task instance
    tiny_sc = replace(sc, md_count=10)
    t_small, d_small, s_small = generate_system(tiny_sc, seed=77)
    bpso_res_1 = run_bpso(t_small, d_small, s_small, replace(tiny_sc, assignment_mode="cara"), BPSOConfig(particles=6, iterations=4, seed=77))
    bpso_res_2 = run_bpso(t_small, d_small, s_small, replace(tiny_sc, assignment_mode="cara"), BPSOConfig(particles=6, iterations=4, seed=77))
    assert np.array_equal(bpso_res_1.offload_bits, bpso_res_2.offload_bits)
    assert bpso_res_1.best_utility == bpso_res_2.best_utility

    orig = run_original_method(t_small, d_small, s_small, tiny_sc, seed=77)
    mod = run_modified_method(t_small, d_small, s_small, tiny_sc, seed=77)
    jtora = run_jtora_surrogate(t_small, d_small, s_small, tiny_sc, seed=77, max_rounds=1)
    nfa = run_nfa(t_small, d_small, s_small, tiny_sc, seed=77, fireflies=4, iterations=2)
    for res in (orig, mod, jtora, nfa):
        assert math.isfinite(res.utility) and 0.0 < res.reliability <= 1.0
    print("[PASS] Core APIs, determinism, load-balance sanity, and baselines")


def test_redraw_scripts(tmp_root: Path) -> None:
    redraw_specs = [
        (
            "redraw_experiment1.py",
            REPO_ROOT / "experiment1" / "results" / "paper_strict_utility_avg.csv",
            tmp_root / "redraw_exp1",
            ["paper_strict_utility_avg.png", "paper_strict_our_advantage_combined.png"],
        ),
        (
            "redraw_experiment2.py",
            REPO_ROOT / "experiment2" / "results" / "paper_experiment2_input_data.csv",
            tmp_root / "redraw_exp2",
            ["paper_experiment2_input_data.png"],
        ),
        (
            "redraw_experiment3.py",
            REPO_ROOT / "experiment3" / "results" / "paper_experiment3_workload.csv",
            tmp_root / "redraw_exp3",
            ["paper_experiment3_workload.png"],
        ),
    ]
    for script_name, csv_path, out_dir, expected_files in redraw_specs:
        _run_cmd(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / script_name),
                "--csv",
                str(csv_path),
                "--out-dir",
                str(out_dir),
            ],
            cwd=REPO_ROOT,
        )
        for fn in expected_files:
            fp = out_dir / fn
            assert fp.exists() and fp.stat().st_size > 0, f"Missing or empty redraw output: {fp}"
    print("[PASS] Redraw scripts (Exp 1-3) against archived CSVs")


def test_experiment4_smoke(tmp_root: Path) -> None:
    out_dir = tmp_root / "exp4"
    _run_cmd(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_experiment4_load_distribution.py"),
            "--repeats",
            "1",
            "--particles",
            "4",
            "--iterations",
            "2",
            "--out-dir",
            str(out_dir),
        ],
        cwd=REPO_ROOT,
    )
    expected = [
        "load_result_overview.csv",
        "load_replay_overview.csv",
        "load_imbalance_vs_user_scale.png",
        "normalized_load_distribution_medium_n80.png",
        "load_imbalance_utility_scatter.png",
        "paper_experiment4_analysis.md",
    ]
    for fn in expected:
        fp = out_dir / fn
        assert fp.exists() and fp.stat().st_size > 0, f"Missing or empty Exp 4 smoke output: {fp}"
    print("[PASS] Experiment 4 small-grid smoke run")


def test_cli_help_and_exp5_helper() -> None:
    scripts = [
        "run_experiment1_user_scale.py",
        "run_experiment2_input_data.py",
        "run_experiment3_workload.py",
        "run_experiment4_load_distribution.py",
        "run_experiment5_runtime_scalability.py",
        "redraw_experiment1.py",
        "redraw_experiment2.py",
        "redraw_experiment3.py",
    ]
    for name in scripts:
        _run_cmd([sys.executable, str(REPO_ROOT / "scripts" / name), "--help"], cwd=REPO_ROOT)

    # Fast synthetic assignment check matching Experiment 5 assignment-only benchmark structure
    sc = ScenarioConfig(md_count=100, es_count=5, es_freq_ghz=(6.0, 9.0, 12.0, 16.0, 20.0), uplink_with_interference=False)
    tasks, devices, servers = generate_system(sc, seed=120000)
    offload_bits = np.ones(sc.md_count, dtype=int)
    asg_rr = build_assignment(tasks, devices, servers, offload_bits, sc.lambda_ref, sc.f_ref_ghz, mode="rr")
    asg_cara = build_assignment(tasks, devices, servers, offload_bits, sc.lambda_ref, sc.f_ref_ghz, mode="cara")
    assert len(asg_rr) == sc.md_count and len(asg_cara) == sc.md_count
    print("[PASS] All script --help checks and Exp 5 fast assignment check")


def test_full_smoke(tmp_root: Path) -> None:
    for script_name, sub_dir, expected_files in [
        ("run_experiment1_user_scale.py", "exp1", ["paper_strict_utility_avg.csv", "paper_strict_utility_avg.png", "paper_strict_our_advantage_combined.png"]),
        ("run_experiment2_input_data.py", "exp2", ["paper_experiment2_input_data.csv", "paper_experiment2_input_data.png"]),
        ("run_experiment3_workload.py", "exp3", ["paper_experiment3_workload.csv", "paper_experiment3_workload.png"]),
    ]:
        out_dir = tmp_root / sub_dir
        _run_cmd(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / script_name),
                "--repeats",
                "1",
                "--out-dir",
                str(out_dir),
            ],
            cwd=REPO_ROOT,
        )
        for fn in expected_files:
            fp = out_dir / fn
            assert fp.exists() and fp.stat().st_size > 0, f"Missing or empty output: {fp}"

    exp5_out = tmp_root / "exp5"
    _run_cmd(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_experiment5_runtime_scalability.py"),
            "--full-repeats",
            "1",
            "--assignment-repeats",
            "2",
            "--particles",
            "4",
            "--iterations",
            "2",
            "--out-dir",
            str(exp5_out),
        ],
        cwd=REPO_ROOT,
    )
    assert (exp5_out / "runtime_overview.csv").exists()
    print("[PASS] Full 1-repeat smoke runs for Exp 1-3 and Exp 5")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test for CARA-MEC")
    parser.add_argument(
        "--full-smoke",
        action="store_true",
        help="Also execute 1-repeat runs of Exp 1-3 and Exp 5 into a temp directory (slower).",
    )
    args = parser.parse_args()

    t0 = perf_counter()
    test_core_apis_and_determinism()
    test_cli_help_and_exp5_helper()
    with tempfile.TemporaryDirectory(prefix="cara_mec_smoke_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        test_redraw_scripts(tmp_root)
        test_experiment4_smoke(tmp_root)
        if args.full_smoke:
            test_full_smoke(tmp_root)

    elapsed = perf_counter() - t0
    print(f"ALL SMOKE TESTS PASSED in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
