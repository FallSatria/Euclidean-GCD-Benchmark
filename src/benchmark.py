from __future__ import annotations

import time
from typing import Any

import pandas as pd

from src.algorithms import gcd_iterative, gcd_recursive, simplify_ratio
from src.data_loader import SCENARIO_LABELS, RoutePair, generate_test_pairs


def _time_algorithm_over_pairs(
    pairs: list[tuple[int, int]],
    method: str,
    repetitions: int,
) -> tuple[float, float]:
    fn = gcd_iterative if method == "iterative" else gcd_recursive
    total_ns = 0
    last_total_steps = 0

    for _ in range(repetitions):
        start_ns = time.perf_counter_ns()
        total_steps = 0
        for a, b in pairs:
            _, steps = fn(a, b)
            total_steps += steps
        elapsed_ns = time.perf_counter_ns() - start_ns
        total_ns += elapsed_ns
        last_total_steps = total_steps

    avg_ns = total_ns / repetitions
    avg_steps = last_total_steps / len(pairs) if pairs else 0.0
    return avg_ns, avg_steps


def _format_speedup(iter_ns: float | None, rec_ns: float | None) -> tuple[float | None, str]:
    if iter_ns is None or rec_ns is None:
        return None, "-"

    diff_ns = rec_ns - iter_ns
    if iter_ns > 0 and rec_ns > 0:
        if iter_ns < rec_ns:
            ratio = rec_ns / iter_ns
            return diff_ns, f"Iteratif {ratio:.2f}x lebih cepat"
        if rec_ns < iter_ns:
            ratio = iter_ns / rec_ns
            return diff_ns, f"Rekursif {ratio:.2f}x lebih cepat"
    return diff_ns, "Setara (1.00x)"


def run_single_benchmark(
    n: int,
    scenario: str,
    mode: str = "both",
    repetitions: int = 5,
    df: pd.DataFrame | None = None,
    sample_limit: int = 10,
) -> dict[str, Any]:
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("Jumlah pengulangan (repetitions) harus bilangan bulat >= 1.")

    mode_norm = mode.strip().lower()
    if mode_norm not in {"iterative", "recursive", "both"}:
        raise ValueError("Mode harus salah satu dari: 'iterative', 'recursive', 'both'.")

    # Siapkan pasangan data di luar pengukuran waktu
    route_pairs: list[RoutePair] = generate_test_pairs(scenario=scenario, n=n, df=df)
    numeric_pairs: list[tuple[int, int]] = [(rp.a, rp.b) for rp in route_pairs]

    iter_ns: float | None = None
    rec_ns: float | None = None
    avg_steps: float = 0.0

    if mode_norm in {"iterative", "both"}:
        iter_ns, avg_steps = _time_algorithm_over_pairs(numeric_pairs, "iterative", repetitions)

    if mode_norm in {"recursive", "both"}:
        rec_ns, rec_steps = _time_algorithm_over_pairs(numeric_pairs, "recursive", repetitions)
        avg_steps = rec_steps if iter_ns is None else avg_steps

    diff_ns, speedup_label = _format_speedup(iter_ns, rec_ns)

    # Ambil sampel penyederhanaan rasio untuk ditampilkan di tabel detail
    sample_method = "recursive" if mode_norm == "recursive" else "iterative"
    samples: list[dict[str, Any]] = []
    for rp in route_pairs[:sample_limit]:
        res = simplify_ratio(rp.a, rp.b, method=sample_method)
        samples.append(
            {
                "Rute A": rp.route_a,
                "Kapasitas A": res["a"],
                "Rute B": rp.route_b,
                "Kapasitas B": res["b"],
                "GCD (FPB)": res["gcd"],
                "Rasio Awal": res["initial_ratio"],
                "Rasio Sederhana": res["simplified_ratio"],
                "Langkah Modulo": res["steps"],
            }
        )

    scenario_norm = scenario.strip().lower()
    return {
        "n": n,
        "scenario": scenario_norm,
        "scenario_label": SCENARIO_LABELS.get(scenario_norm, scenario_norm),
        "mode": mode_norm,
        "repetitions": repetitions,
        "iterative_ns": iter_ns,
        "recursive_ns": rec_ns,
        "iterative_us": iter_ns / 1_000.0 if iter_ns is not None else None,
        "recursive_us": rec_ns / 1_000.0 if rec_ns is not None else None,
        "iterative_ms": iter_ns / 1_000_000.0 if iter_ns is not None else None,
        "recursive_ms": rec_ns / 1_000_000.0 if rec_ns is not None else None,
        "diff_us": diff_ns / 1_000.0 if diff_ns is not None else None,
        "diff_ms": diff_ns / 1_000_000.0 if diff_ns is not None else None,
        "speedup_label": speedup_label,
        "avg_steps": avg_steps,
        "samples": samples,
    }


def run_multi_size_benchmark(
    input_sizes: list[int],
    scenario: str,
    mode: str = "both",
    repetitions: int = 5,
    df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if not input_sizes:
        raise ValueError("Daftar ukuran input (input_sizes) tidak boleh kosong.")

    valid_sizes = sorted({int(n) for n in input_sizes})
    if any(n <= 0 for n in valid_sizes):
        raise ValueError("Semua ukuran input n harus bernilai positif (>= 1).")

    rows: list[dict[str, Any]] = []
    for n in valid_sizes:
        result = run_single_benchmark(
            n=n,
            scenario=scenario,
            mode=mode,
            repetitions=repetitions,
            df=df,
            sample_limit=0,
        )
        result.pop("samples", None)
        rows.append(result)

    return pd.DataFrame(rows)


def run_all_scenarios_benchmark(
    input_sizes: list[int],
    mode: str = "both",
    repetitions: int = 5,
    df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for scenario in ("best", "average", "worst"):
        frame = run_multi_size_benchmark(
            input_sizes=input_sizes,
            scenario=scenario,
            mode=mode,
            repetitions=repetitions,
            df=df,
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
