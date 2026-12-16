from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import pandas as pd

DEFAULT_DATA_PATH = Path("data") / "amazon_delivery.csv"

SCENARIO_LABELS: dict[str, str] = {
    "average": "Average Case (data riil Amazon)",
    "best": "Best Case (Ω(1), kelipatan langsung)",
    "worst": "Worst Case (O(log n), Teorema Lamé)",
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
    areas = ("Urban", "Metropolitan", "Semi-Urban", "Other")
    vehicles = ("motorcycle", "scooter", "van", "bicycle")
    return pd.DataFrame(
        [
            {
                "Order_ID": f"SYN{i + 1:06d}",
                "Order_Date": f"2022-03-{(i % 28) + 1:02d}",
                "Area": areas[i % len(areas)],
                "Vehicle": vehicles[(i // 3) % len(vehicles)],
                "Delivery_Time": 15 + ((i * 37 + 19) % 266),
            }
            for i in range(num_rows)
        ]
    )


def clean_amazon_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    raw_rows = len(df)
    if "Delivery_Time" not in df.columns:
        raise ValueError("Kolom wajib 'Delivery_Time' tidak ditemukan pada file CSV.")

    cleaned = df.copy()
    cleaned["Delivery_Time"] = pd.to_numeric(cleaned["Delivery_Time"], errors="coerce")
    cleaned = cleaned[cleaned["Delivery_Time"] > 0].copy()
    cleaned["Delivery_Time"] = cleaned["Delivery_Time"].round().astype(int)

    defaults = (
        ("Order_Date", "Unknown-Date"),
        ("Area", "Unknown-Area"),
        ("Vehicle", "Unknown-Vehicle"),
    )
    for col, fallback_val in defaults:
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
    target_path = Path(csv_path) if csv_path is not None else DEFAULT_DATA_PATH

    if uploaded_file is not None:
        source: Any = uploaded_file
        label = f"Unggahan pengguna ({getattr(uploaded_file, 'name', 'uploaded.csv')})"
    elif target_path.is_file():
        source = target_path
        label = f"Dataset lokal ({target_path.as_posix()})"
    else:
        fallback_df = _generate_fallback_dataframe()
        rows = len(fallback_df)
        return DatasetBundle(
            df=fallback_df,
            source_label="Data sintetis (fallback)",
            is_fallback=True,
            raw_rows=rows,
            valid_rows=rows,
            warning_message=(
                f"File '{target_path.as_posix()}' tidak ditemukan. Sementara memakai data sintetis; "
                "unggah `amazon_delivery.csv` lewat sidebar untuk memakai data asli."
            ),
        )

    cleaned_df, raw_rows = clean_amazon_dataframe(pd.read_csv(source))
    return DatasetBundle(
        df=cleaned_df,
        source_label=label,
        is_fallback=False,
        raw_rows=raw_rows,
        valid_rows=len(cleaned_df),
    )


def _build_average_case_pairs(df: pd.DataFrame, n: int) -> list[RoutePair]:
    grouped = (
        df.groupby(["Order_Date", "Area", "Vehicle"], sort=True)
        .size()
        .reset_index(name="Order_Volume")
    )

    pairs: list[RoutePair] = []
    route_pair_count = min(n, max(0, len(grouped) - 1))
    if route_pair_count > 0:
        subset = grouped.iloc[: route_pair_count + 1]
        labels = [
            f"{row.Order_Date} | {row.Area} ({row.Vehicle})"
            for row in subset.itertuples(index=False)
        ]
        vols = [int(v) for v in subset["Order_Volume"].tolist()]
        pairs.extend(
            RoutePair(route_a=labels[i], route_b=labels[i + 1], a=vols[i], b=vols[i + 1])
            for i in range(route_pair_count)
        )

    # Lanjutkan dengan pasangan Delivery_Time berurutan bila n melebihi jumlah rute unik
    remaining = n - len(pairs)
    if remaining > 0:
        times = df["Delivery_Time"].astype(int).tolist()
        areas = df["Area"].astype(str).tolist()
        vehicles = df["Vehicle"].astype(str).tolist()
        total = len(times)
        for idx in range(remaining):
            i_a = idx % total
            i_b = (idx + 1) % total
            pairs.append(
                RoutePair(
                    route_a=f"Order #{i_a + 1} ({areas[i_a]} - {vehicles[i_a]})",
                    route_b=f"Order #{i_b + 1} ({areas[i_b]} - {vehicles[i_b]})",
                    a=times[i_a],
                    b=times[i_b],
                )
            )

    return pairs


def _build_best_case_pairs(n: int) -> list[RoutePair]:
    # a kelipatan langsung dari b agar selesai dalam 1 operasi modulo
    pairs: list[RoutePair] = []
    for i in range(n):
        b = 10 + (i % 500)
        a = b * (2 + (i % 15))
        pairs.append(
            RoutePair(
                route_a=f"Rute-Best-A#{i + 1}",
                route_b=f"Rute-Best-B#{i + 1}",
                a=a,
                b=b,
            )
        )
    return pairs


def _build_worst_case_pairs(n: int) -> list[RoutePair]:
    # Pasangan Fibonacci berurutan F_35..F_69 menghasilkan langkah maksimum (Teorema Lamé)
    min_k, span = 35, 35
    fibs = [0, 1]
    for _ in range(2, min_k + span + 1):
        fibs.append(fibs[-1] + fibs[-2])

    pairs: list[RoutePair] = []
    for i in range(n):
        k = min_k + (i % span)
        pairs.append(
            RoutePair(
                route_a=f"Rute-Fib(F_{k})#{i + 1}",
                route_b=f"Rute-Fib(F_{k - 1})#{i + 1}",
                a=fibs[k],
                b=fibs[k - 1],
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
        source_df = _generate_fallback_dataframe() if df is None or df.empty else df
        return _build_average_case_pairs(source_df, n)
    if scenario_norm == "best":
        return _build_best_case_pairs(n)
    if scenario_norm == "worst":
        return _build_worst_case_pairs(n)

    raise ValueError(
        f"Skenario tidak dikenal: '{scenario}'. Pilih salah satu: 'average', 'best', 'worst'."
    )
