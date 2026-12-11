from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import pandas as pd

DEFAULT_DATA_PATH = Path("data") / "amazon_delivery.csv"

SCENARIO_LABELS: dict[str, str] = {
    "average": "Average Case (Data Riil Amazon)",
    "best": "Best Case (Ω(1) — Kelipatan Langsung)",
    "worst": "Worst Case (O(log n) — Teorema Lamé)",
}


@dataclass(frozen=True)
class RoutePair:
    route_a: str
    route_b: str
    a: int
    b: int


@dataclass
class DatasetBundle:
    df: pd.DataFrame
    source_label: str
    is_fallback: bool
    raw_rows: int
    valid_rows: int
    warning_message: str | None = None


def _generate_fallback_dataframe(num_rows: int = 1200) -> pd.DataFrame:
    # Data sintetis deterministik jika file CSV belum tersedia
    areas = ["Urban", "Metropolitan", "Semi-Urban", "Other"]
    vehicles = ["motorcycle", "scooter", "van", "bicycle"]
    dates = [f"2022-03-{(i % 28) + 1:02d}" for i in range(num_rows)]

    records: list[dict[str, Any]] = []
    for i in range(num_rows):
        delivery_time = 15 + ((i * 37 + 19) % 266)
        records.append(
            {
                "Order_ID": f"SYN{i + 1:06d}",
                "Order_Date": dates[i],
                "Area": areas[i % len(areas)],
                "Vehicle": vehicles[(i // 3) % len(vehicles)],
                "Delivery_Time": delivery_time,
            }
        )
    return pd.DataFrame(records)


def clean_amazon_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    raw_rows = len(df)
    cleaned = df.copy()

    if "Delivery_Time" not in cleaned.columns:
        raise ValueError("Kolom wajib 'Delivery_Time' tidak ditemukan pada file CSV.")

    cleaned["Delivery_Time"] = pd.to_numeric(cleaned["Delivery_Time"], errors="coerce")
    cleaned = cleaned.dropna(subset=["Delivery_Time"])
    cleaned = cleaned[cleaned["Delivery_Time"] > 0].copy()
    cleaned["Delivery_Time"] = cleaned["Delivery_Time"].round().astype(int)

    for col, fallback_val in (
        ("Order_Date", "Unknown-Date"),
        ("Area", "Unknown-Area"),
        ("Vehicle", "Unknown-Vehicle"),
    ):
        if col in cleaned.columns:
            cleaned[col] = (
                cleaned[col]
                .fillna(fallback_val)
                .astype(str)
                .str.strip()
                .replace({"": fallback_val, "nan": fallback_val, "NaN": fallback_val})
            )
        else:
            cleaned[col] = fallback_val

    cleaned = cleaned.reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("Dataset tidak memiliki baris valid setelah pembersihan nilai kosong/non-positif.")

    return cleaned, raw_rows


def load_dataset(
    csv_path: str | Path | None = None,
    uploaded_file: IO[bytes] | IO[str] | None = None,
) -> DatasetBundle:
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        cleaned_df, raw_rows = clean_amazon_dataframe(raw_df)
        file_name = getattr(uploaded_file, "name", "uploaded.csv")
        return DatasetBundle(
            df=cleaned_df,
            source_label=f"Unggahan Pengguna ({file_name})",
            is_fallback=False,
            raw_rows=raw_rows,
            valid_rows=len(cleaned_df),
        )

    target_path = Path(csv_path) if csv_path is not None else DEFAULT_DATA_PATH
    if target_path.exists() and target_path.is_file():
        raw_df = pd.read_csv(target_path)
        cleaned_df, raw_rows = clean_amazon_dataframe(raw_df)
        return DatasetBundle(
            df=cleaned_df,
            source_label=f"Dataset Lokal ({target_path.as_posix()})",
            is_fallback=False,
            raw_rows=raw_rows,
            valid_rows=len(cleaned_df),
        )

    fallback_df = _generate_fallback_dataframe()
    return DatasetBundle(
        df=fallback_df,
        source_label="Mode Fallback (Data Sintetis Terstruktur)",
        is_fallback=True,
        raw_rows=len(fallback_df),
        valid_rows=len(fallback_df),
        warning_message=(
            f"File '{target_path.as_posix()}' tidak ditemukan. Aplikasi menggunakan data sintetis "
            "terstruktur sebagai fallback. Anda dapat mengunggah file `amazon_delivery.csv` melalui sidebar."
        ),
    )


def _build_average_case_pairs(df: pd.DataFrame, n: int) -> list[RoutePair]:
    pairs: list[RoutePair] = []

    # Agregasi volume pesanan per rute terlebih dahulu
    grouped = (
        df.groupby(["Order_Date", "Area", "Vehicle"], sort=True)
        .size()
        .reset_index(name="Order_Volume")
    )
    grouped = grouped[grouped["Order_Volume"] > 0].reset_index(drop=True)

    num_routes = len(grouped)
    if num_routes >= 2:
        route_labels = [
            f"{row.Order_Date} | {row.Area} ({row.Vehicle})"
            for row in grouped.itertuples(index=False)
        ]
        route_vols = [int(v) for v in grouped["Order_Volume"].tolist()]

        for idx in range(0, num_routes - 1):
            if len(pairs) >= n:
                break
            pairs.append(
                RoutePair(
                    route_a=route_labels[idx],
                    route_b=route_labels[idx + 1],
                    a=route_vols[idx],
                    b=route_vols[idx + 1],
                )
            )

    # Jika n melebihi jumlah pasangan rute unik, lanjutkan dengan pasangan Delivery_Time
    if len(pairs) < n:
        delivery_times = df["Delivery_Time"].astype(int).tolist()
        areas = df["Area"].astype(str).tolist()
        vehicles = df["Vehicle"].astype(str).tolist()
        total_rows = len(delivery_times)

        idx = 0
        while len(pairs) < n:
            i_a = idx % total_rows
            i_b = (idx + 1) % total_rows
            pairs.append(
                RoutePair(
                    route_a=f"Order #{i_a + 1} ({areas[i_a]} - {vehicles[i_a]})",
                    route_b=f"Order #{i_b + 1} ({areas[i_b]} - {vehicles[i_b]})",
                    a=delivery_times[i_a],
                    b=delivery_times[i_b],
                )
            )
            idx += 1

    return pairs


def _build_best_case_pairs(n: int) -> list[RoutePair]:
    # a selalu kelipatan langsung dari b sehingga berhenti dalam 1 langkah modulo
    pairs: list[RoutePair] = []
    for i in range(n):
        b = 10 + (i % 500)
        multiplier = 2 + (i % 15)
        a = b * multiplier
        pairs.append(
            RoutePair(
                route_a=f"Rute-Best-A#{i + 1}",
                route_b=f"Rute-Best-B#{i + 1}",
                a=a,
                b=b,
            )
        )
    return pairs


def _precompute_fibonacci(max_index: int) -> list[int]:
    fibs = [0, 1]
    for _ in range(2, max_index + 1):
        fibs.append(fibs[-1] + fibs[-2])
    return fibs


def _build_worst_case_pairs(n: int) -> list[RoutePair]:
    # Pasangan Fibonacci berurutan (F_35..F_69) sesuai Teorema Lamé
    min_k = 35
    span = 35
    fibs = _precompute_fibonacci(min_k + span)

    pairs: list[RoutePair] = []
    for i in range(n):
        k = min_k + (i % span)
        a = fibs[k]
        b = fibs[k - 1]
        pairs.append(
            RoutePair(
                route_a=f"Rute-Fib(F_{k})#{i + 1}",
                route_b=f"Rute-Fib(F_{k - 1})#{i + 1}",
                a=a,
                b=b,
            )
        )
    return pairs


def generate_test_pairs(
    scenario: str,
    n: int,
    df: pd.DataFrame | None = None,
) -> list[RoutePair]:
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("Ukuran input n harus berupa bilangan bulat positif (>= 1).")

    scenario_norm = scenario.strip().lower()
    if scenario_norm == "average":
        if df is None or df.empty:
            df = _generate_fallback_dataframe()
        return _build_average_case_pairs(df, n)
    if scenario_norm == "best":
        return _build_best_case_pairs(n)
    if scenario_norm == "worst":
        return _build_worst_case_pairs(n)

    raise ValueError(
        f"Skenario tidak dikenal: '{scenario}'. Pilih salah satu: 'average', 'best', 'worst'."
    )
