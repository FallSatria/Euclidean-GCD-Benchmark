"""Unit tests for Euclidean algorithms, dataset loader, and benchmark runner."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from src.algorithms import gcd_iterative, gcd_recursive, simplify_ratio
from src.benchmark import (
    run_all_scenarios_benchmark,
    run_multi_size_benchmark,
    run_single_benchmark,
)
from src.data_loader import (
    DEFAULT_DATA_PATH,
    clean_amazon_dataframe,
    generate_test_pairs,
    load_dataset,
)


class TestEuclideanAlgorithms:
    """Validate correctness and step consistency against `math.gcd`."""

    @pytest.mark.parametrize(
        "a, b",
        [
            (48, 18),
            (18, 48),
            (100, 25),
            (25, 100),
            (17, 13),
            (1, 1),
            (270, 192),
            (1071, 462),
            (987654321, 123456789),
            (144, 89),  # Fibonacci pair
            (10946, 6765),  # Fibonacci pair
        ],
    )
    def test_gcd_matches_math_gcd_and_step_counts_equal(self, a: int, b: int) -> None:
        g_iter, steps_iter = gcd_iterative(a, b)
        g_rec, steps_rec = gcd_recursive(a, b)
        expected = math.gcd(a, b)

        assert g_iter == expected
        assert g_rec == expected
        assert steps_iter == steps_rec
        assert steps_iter >= 1

    @pytest.mark.parametrize(
        "a, b",
        [
            (-48, 18),
            (48, -18),
            (-48, -18),
            (15, 0),
            (0, 15),
            (-15, 0),
            (0, -15),
        ],
    )
    def test_edge_cases_negative_and_single_zero(self, a: int, b: int) -> None:
        g_iter, steps_iter = gcd_iterative(a, b)
        g_rec, steps_rec = gcd_recursive(a, b)
        expected = math.gcd(a, b)

        assert g_iter == expected
        assert g_rec == expected
        assert steps_iter == steps_rec

    def test_zero_zero_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            gcd_iterative(0, 0)
        with pytest.raises(ValueError):
            gcd_recursive(0, 0)

    @pytest.mark.parametrize("bad_a, bad_b", [(12.5, 4), ("12", 4), (True, 5), (5, None)])
    def test_non_integer_raises_type_error(self, bad_a: object, bad_b: object) -> None:
        with pytest.raises(TypeError):
            gcd_iterative(bad_a, bad_b)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            gcd_recursive(bad_a, bad_b)  # type: ignore[arg-type]

    @pytest.mark.parametrize("method", ["iterative", "recursive"])
    def test_simplify_ratio(self, method: str) -> None:
        result = simplify_ratio(120, 45, method=method)
        assert result["gcd"] == 15
        assert result["simplified_a"] == 8
        assert result["simplified_b"] == 3
        assert result["initial_ratio"] == "120:45"
        assert result["simplified_ratio"] == "8:3"
        assert result["steps"] > 0

    def test_simplify_ratio_invalid_method(self) -> None:
        with pytest.raises(ValueError):
            simplify_ratio(12, 8, method="binary")


class TestScenariosAndDataLoader:
    """Validate dataset loading, cleaning, fallback, and scenario generators."""

    def test_best_case_always_one_step(self) -> None:
        pairs = generate_test_pairs("best", n=200)
        assert len(pairs) == 200
        for rp in pairs:
            g_iter, steps_iter = gcd_iterative(rp.a, rp.b)
            g_rec, steps_rec = gcd_recursive(rp.a, rp.b)
            assert g_iter == g_rec == math.gcd(rp.a, rp.b) == rp.b
            assert steps_iter == steps_rec == 1

    def test_worst_case_lame_theorem_fibonacci_pairs(self) -> None:
        pairs = generate_test_pairs("worst", n=100)
        assert len(pairs) == 100
        for rp in pairs:
            g_iter, steps_iter = gcd_iterative(rp.a, rp.b)
            g_rec, steps_rec = gcd_recursive(rp.a, rp.b)
            assert g_iter == g_rec == math.gcd(rp.a, rp.b) == 1
            assert steps_iter == steps_rec
            assert steps_iter >= 33  # F_35, F_34 takes 33 steps

    def test_average_case_on_real_dataset(self) -> None:
        bundle = load_dataset(DEFAULT_DATA_PATH)
        assert not bundle.is_fallback
        assert bundle.valid_rows > 0

        pairs = generate_test_pairs("average", n=500, df=bundle.df)
        assert len(pairs) == 500
        for rp in pairs:
            assert rp.a > 0 and rp.b > 0
            g_iter, steps_iter = gcd_iterative(rp.a, rp.b)
            g_rec, steps_rec = gcd_recursive(rp.a, rp.b)
            assert g_iter == g_rec == math.gcd(rp.a, rp.b)
            assert steps_iter == steps_rec

    def test_fallback_when_file_missing(self, tmp_path: Path) -> None:
        missing_file = tmp_path / "does_not_exist.csv"
        bundle = load_dataset(missing_file)
        assert bundle.is_fallback is True
        assert bundle.warning_message is not None
        assert bundle.valid_rows > 0

    def test_clean_dataframe_filters_nan_and_non_positive(self) -> None:
        dirty_df = pd.DataFrame(
            {
                "Order_Date": ["2022-03-19", "2022-03-19", "2022-03-20", None],
                "Area": ["Urban ", "Metropolitian ", "Urban", ""],
                "Vehicle": ["motorcycle ", "scooter", "van", "scooter"],
                "Delivery_Time": [120, -5, 0, "NaN"],
            }
        )
        cleaned, raw_rows = clean_amazon_dataframe(dirty_df)
        assert raw_rows == 4
        assert len(cleaned) == 1
        assert cleaned.loc[0, "Area"] == "Urban"
        assert cleaned.loc[0, "Vehicle"] == "motorcycle"
        assert int(cleaned.loc[0, "Delivery_Time"]) == 120

    def test_invalid_n_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            generate_test_pairs("best", n=0)
        with pytest.raises(ValueError):
            generate_test_pairs("best", n=-10)


class TestBenchmarkRunner:
    """Validate timing precision, isolation, and multi-size / multi-scenario outputs."""

    def test_single_benchmark_positive_timing_at_n_100(self) -> None:
        result = run_single_benchmark(n=100, scenario="worst", mode="both", repetitions=3)
        assert result["iterative_ns"] is not None and result["iterative_ns"] > 0
        assert result["recursive_ns"] is not None and result["recursive_ns"] > 0
        assert result["avg_steps"] >= 33
        assert len(result["samples"]) == 10

    def test_multi_size_and_all_scenarios_benchmark(self) -> None:
        bundle = load_dataset(DEFAULT_DATA_PATH)
        sizes = [10, 50, 100]

        df_single = run_multi_size_benchmark(
            input_sizes=sizes,
            scenario="average",
            mode="both",
            repetitions=2,
            df=bundle.df,
        )
        assert list(df_single["n"]) == sizes
        assert (df_single["iterative_ns"] > 0).all()
        assert (df_single["recursive_ns"] > 0).all()

        df_all = run_all_scenarios_benchmark(
            input_sizes=sizes,
            mode="both",
            repetitions=2,
            df=bundle.df,
        )
        assert len(df_all) == len(sizes) * 3
        assert set(df_all["scenario"]) == {"best", "average", "worst"}
