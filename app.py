from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.benchmark import (
    run_all_scenarios_benchmark,
    run_multi_size_benchmark,
    run_single_benchmark,
)
from src.data_loader import DEFAULT_DATA_PATH, SCENARIO_LABELS, DatasetBundle, load_dataset

# Backend non-interaktif agar ekspor PNG berjalan stabil di server
matplotlib.use("Agg")

DEFAULT_PRESET_SIZES = "10, 50, 100, 500, 1000, 5000, 10000"

MODE_OPTIONS: dict[str, str] = {
    "Bandingkan Keduanya (Iteratif vs Rekursif)": "both",
    "Iteratif saja": "iterative",
    "Rekursif saja": "recursive",
}

SCENARIO_OPTIONS: dict[str, str] = {
    "Average Case (Data Riil Amazon)": "average",
    "Best Case (Ω(1) — Kelipatan Langsung)": "best",
    "Worst Case (O(log n) — Teorema Lamé)": "worst",
}


@st.cache_data(show_spinner=False)
def _load_local_dataset_cached(csv_path_str: str) -> DatasetBundle:
    return load_dataset(csv_path=Path(csv_path_str))


@st.cache_data(show_spinner=False)
def _load_uploaded_dataset_cached(file_bytes: bytes, file_name: str) -> DatasetBundle:
    buffer = io.BytesIO(file_bytes)
    buffer.name = file_name  # type: ignore[attr-defined]
    return load_dataset(uploaded_file=buffer)


def parse_input_sizes(raw_text: str) -> tuple[list[int] | None, str | None]:
    stripped = raw_text.strip()
    if not stripped:
        return None, "Daftar ukuran input (n) tidak boleh kosong."

    tokens = [tok.strip() for tok in stripped.split(",") if tok.strip() != ""]
    if not tokens:
        return None, "Masukkan minimal satu angka bulat positif, dipisahkan koma."

    parsed: list[int] = []
    for tok in tokens:
        if not tok.isdigit():
            return None, f"Nilai '{tok}' tidak valid. Gunakan hanya bilangan bulat positif (contoh: 10, 50, 100)."
        val = int(tok)
        if val <= 0 or val > 40000:
            return None, f"Ukuran input n={val} berada di luar rentang yang diizinkan (1 sampai 40.000)."
        parsed.append(val)

    return sorted(set(parsed)), None


def format_benchmark_table(df_raw: pd.DataFrame, time_unit: str) -> pd.DataFrame:
    unit_suffix = "µs" if time_unit == "us" else "ms"
    iter_col = f"iterative_{time_unit}"
    rec_col = f"recursive_{time_unit}"
    diff_col = f"diff_{time_unit}"

    display_rows: list[dict[str, Any]] = []
    for row in df_raw.itertuples(index=False):
        iter_val = getattr(row, iter_col)
        rec_val = getattr(row, rec_col)
        diff_val = getattr(row, diff_col)

        display_rows.append(
            {
                "Ukuran Input (n)": int(row.n),
                "Skenario Uji": row.scenario_label,
                f"Rata-rata Waktu Iteratif ({unit_suffix})": (
                    round(float(iter_val), 4) if pd.notna(iter_val) else None
                ),
                f"Rata-rata Waktu Rekursif ({unit_suffix})": (
                    round(float(rec_val), 4) if pd.notna(rec_val) else None
                ),
                f"Selisih Waktu ({unit_suffix})": (
                    round(float(diff_val), 4) if pd.notna(diff_val) else None
                ),
                "Rasio Kecepatan": row.speedup_label,
                "Rata-rata Langkah Modulo": round(float(row.avg_steps), 2),
            }
        )

    return pd.DataFrame(display_rows)


def build_plotly_single_scenario_chart(
    df_raw: pd.DataFrame,
    scenario_label: str,
    mode: str,
    time_unit: str,
) -> go.Figure:
    unit_suffix = "µs" if time_unit == "us" else "ms"
    iter_col = f"iterative_{time_unit}"
    rec_col = f"recursive_{time_unit}"

    fig = go.Figure()

    if mode in {"iterative", "both"} and df_raw[iter_col].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df_raw["n"],
                y=df_raw[iter_col],
                mode="lines+markers",
                name="Euclidean Iteratif",
                line={"color": "#1f77b4", "width": 3},
                marker={"size": 8},
            )
        )

    if mode in {"recursive", "both"} and df_raw[rec_col].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df_raw["n"],
                y=df_raw[rec_col],
                mode="lines+markers",
                name="Euclidean Rekursif",
                line={"color": "#d62728", "width": 3, "dash": "dash"},
                marker={"size": 8, "symbol": "diamond"},
            )
        )

    fig.update_layout(
        title=f"Pertumbuhan Running Time — {scenario_label}",
        xaxis_title="Ukuran Input (n pasangan rute)",
        yaxis_title=f"Rata-rata Running Time ({unit_suffix})",
        hovermode="x unified",
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        xaxis={"showgrid": True, "gridcolor": "#e5e7eb"},
        yaxis={"showgrid": True, "gridcolor": "#e5e7eb"},
        margin={"l": 60, "r": 30, "t": 70, "b": 60},
    )
    return fig


def build_matplotlib_single_scenario_png(
    df_raw: pd.DataFrame,
    scenario_label: str,
    mode: str,
    time_unit: str,
) -> bytes:
    unit_suffix = "µs" if time_unit == "us" else "ms"
    iter_col = f"iterative_{time_unit}"
    rec_col = f"recursive_{time_unit}"

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    if mode in {"iterative", "both"} and df_raw[iter_col].notna().any():
        ax.plot(
            df_raw["n"],
            df_raw[iter_col],
            marker="o",
            linewidth=2.2,
            color="#1f77b4",
            label="Euclidean Iteratif",
        )
    if mode in {"recursive", "both"} and df_raw[rec_col].notna().any():
        ax.plot(
            df_raw["n"],
            df_raw[rec_col],
            marker="D",
            linewidth=2.2,
            linestyle="--",
            color="#d62728",
            label="Euclidean Rekursif",
        )

    ax.set_title(f"Perbandingan Running Time — {scenario_label}", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Ukuran Input (n pasangan rute)", fontsize=10)
    ax.set_ylabel(f"Rata-rata Running Time ({unit_suffix})", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(frameon=True)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def build_plotly_all_scenarios_chart(
    df_all: pd.DataFrame,
    mode: str,
    time_unit: str,
) -> go.Figure:
    unit_suffix = "µs" if time_unit == "us" else "ms"
    iter_col = f"iterative_{time_unit}"
    rec_col = f"recursive_{time_unit}"

    palette = {
        "best": "#2ca02c",
        "average": "#1f77b4",
        "worst": "#d62728",
    }

    fig = go.Figure()
    for scenario_key in ("best", "average", "worst"):
        sub = df_all[df_all["scenario"] == scenario_key]
        if sub.empty:
            continue
        short_name = scenario_key.capitalize() + " Case"
        color = palette[scenario_key]

        if mode in {"iterative", "both"} and sub[iter_col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=sub["n"],
                    y=sub[iter_col],
                    mode="lines+markers",
                    name=f"{short_name} — Iteratif",
                    line={"color": color, "width": 2.8},
                    marker={"size": 7},
                )
            )
        if mode in {"recursive", "both"} and sub[rec_col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=sub["n"],
                    y=sub[rec_col],
                    mode="lines+markers",
                    name=f"{short_name} — Rekursif",
                    line={"color": color, "width": 2.4, "dash": "dash"},
                    marker={"size": 7, "symbol": "diamond"},
                )
            )

    fig.update_layout(
        title="Perbandingan Running Time: Best vs Average vs Worst Case",
        xaxis_title="Ukuran Input (n pasangan rute)",
        yaxis_title=f"Rata-rata Running Time ({unit_suffix})",
        hovermode="x unified",
        template="plotly_white",
        xaxis={"showgrid": True, "gridcolor": "#e5e7eb"},
        yaxis={"showgrid": True, "gridcolor": "#e5e7eb"},
        margin={"l": 60, "r": 30, "t": 70, "b": 60},
    )
    return fig


def build_matplotlib_all_scenarios_png(
    df_all: pd.DataFrame,
    mode: str,
    time_unit: str,
) -> bytes:
    unit_suffix = "µs" if time_unit == "us" else "ms"
    iter_col = f"iterative_{time_unit}"
    rec_col = f"recursive_{time_unit}"

    palette = {
        "best": "#2ca02c",
        "average": "#1f77b4",
        "worst": "#d62728",
    }

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    for scenario_key in ("best", "average", "worst"):
        sub = df_all[df_all["scenario"] == scenario_key]
        if sub.empty:
            continue
        short_name = scenario_key.capitalize() + " Case"
        color = palette[scenario_key]

        if mode in {"iterative", "both"} and sub[iter_col].notna().any():
            ax.plot(
                sub["n"],
                sub[iter_col],
                marker="o",
                linewidth=2.0,
                color=color,
                label=f"{short_name} (Iteratif)",
            )
        if mode in {"recursive", "both"} and sub[rec_col].notna().any():
            ax.plot(
                sub["n"],
                sub[rec_col],
                marker="D",
                linewidth=1.8,
                linestyle="--",
                color=color,
                label=f"{short_name} (Rekursif)",
            )

    ax.set_title(
        "Perbandingan Running Time: Best vs Average vs Worst Case",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Ukuran Input (n pasangan rute)", fontsize=10)
    ax.set_ylabel(f"Rata-rata Running Time ({unit_suffix})", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(frameon=True, fontsize=8.5, ncol=2)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def main() -> None:
    st.set_page_config(
        page_title="Euclidean Route Ratio Benchmarker — Tubes AKA",
        page_icon="📊",
        layout="wide",
    )

    st.title("Euclidean Route Ratio Benchmarker")
    st.caption(
        "Tugas Besar Analisis Kompleksitas Algoritma (AKA) — Topik 8 | "
        "Perbandingan Empiris Algoritma Euclidean Iteratif vs Rekursif pada Amazon Delivery Dataset"
    )

    with st.expander("Ringkasan Studi Kasus & Metodologi Pengukuran", expanded=False):
        st.markdown(
            """
            - **Studi Kasus Logistik:** Menyederhanakan rasio kapasitas pengiriman antar rute
              ($a : b \\rightarrow \\frac{a}{g} : \\frac{b}{g}$) menggunakan **Algoritma Euclidean** murni
              (tanpa `math.gcd`) dalam dua versi: **Iteratif** dan **Rekursif**.
            - **Isolasi Pengukuran:** Timer presisi tinggi (`time.perf_counter_ns()`) hanya mengukur
              *loop* eksekusi algoritma atas $n$ pasangan bilangan bulat yang sudah siap di memori —
              proses *parsing* CSV dan pembuatan pasangan tidak ikut dihitung.
            - **Skenario Kompleksitas:**
              1. **Best Case ($\\Omega(1)$):** $a$ kelipatan langsung dari $b$ ($a \\bmod b = 0$, selesai 1 langkah).
              2. **Average Case (Data Riil Amazon):** Pasangan volume rute & durasi pengiriman valid dari `data/amazon_delivery.csv`.
              3. **Worst Case ($O(\\log(\\min(a, b)))$ — Teorema Lamé):** Pasangan bilangan Fibonacci berurutan $(F_k, F_{k-1})$.
            """
        )

    # Panel kontrol di sidebar
    st.sidebar.header("Panel Kontrol Pengujian")

    st.sidebar.subheader("1. Sumber Dataset")
    uploaded_file = st.sidebar.file_uploader(
        "Unggah CSV (opsional, override data lokal)",
        type=["csv"],
        help="Jika dikosongkan, aplikasi membaca otomatis `data/amazon_delivery.csv` atau masuk ke mode fallback.",
    )

    try:
        if uploaded_file is not None:
            bundle = _load_uploaded_dataset_cached(uploaded_file.getvalue(), uploaded_file.name)
        else:
            bundle = _load_local_dataset_cached(str(DEFAULT_DATA_PATH))
    except Exception as exc:
        st.error(f"Gagal memuat file CSV: {exc}")
        st.stop()

    st.sidebar.subheader("2. Parameter Algoritma & Skenario")
    mode_label = st.sidebar.radio(
        "Mode Algoritma",
        options=list(MODE_OPTIONS.keys()),
        index=0,
    )
    mode_key = MODE_OPTIONS[mode_label]

    scenario_label = st.sidebar.selectbox(
        "Skenario Uji",
        options=list(SCENARIO_OPTIONS.keys()),
        index=0,
    )
    scenario_key = SCENARIO_OPTIONS[scenario_label]

    run_type = st.sidebar.radio(
        "Mode Pengujian Ukuran Input (n)",
        options=["Multi-Size Benchmark (Kurva)", "Single Run (Detail Sampel Rute)"],
        index=0,
    )

    repetitions = st.sidebar.slider(
        "Jumlah Pengulangan (Repetitions)",
        min_value=1,
        max_value=20,
        value=5,
        help="Setiap ukuran n dijalankan sebanyak jumlah pengulangan ini lalu dirata-ratakan untuk mengurangi noise sistem.",
    )

    time_unit_label = st.sidebar.selectbox(
        "Satuan Waktu Tampilan",
        options=["Mikrodetik (µs)", "Milidetik (ms)"],
        index=0,
    )
    time_unit = "us" if "µs" in time_unit_label else "ms"

    sizes_text = DEFAULT_PRESET_SIZES
    single_n = 1000
    include_all_scenarios = True

    if run_type.startswith("Multi-Size"):
        sizes_text = st.sidebar.text_input(
            "Daftar Variasi n (pisahkan koma)",
            value=DEFAULT_PRESET_SIZES,
            help="Rentang tiap n: 1 hingga 40.000. Contoh: 10, 50, 100, 500, 1000, 5000, 10000",
        )
        include_all_scenarios = st.sidebar.checkbox(
            "Sertakan Grafik Perbandingan Best vs Average vs Worst Case",
            value=True,
        )
    else:
        single_n = int(
            st.sidebar.number_input(
                "Ukuran Input Tunggal (n)",
                min_value=1,
                max_value=40000,
                value=1000,
                step=100,
            )
        )

    run_clicked = st.sidebar.button("Jalankan Benchmark", type="primary", width="stretch")

    # Ringkasan status dataset aktif
    status_col1, status_col2, status_col3 = st.columns(3)
    status_col1.metric("Sumber Dataset", "Fallback Sintetis" if bundle.is_fallback else "Amazon Delivery CSV")
    status_col2.metric("Baris Valid", f"{bundle.valid_rows:,}")
    status_col3.metric("Total Baris Mentah", f"{bundle.raw_rows:,}")

    if bundle.is_fallback and bundle.warning_message:
        st.warning(bundle.warning_message)
    else:
        st.success(f"Dataset aktif: **{bundle.source_label}** ({bundle.valid_rows:,} baris valid siap digunakan).")

    st.divider()

    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None

    if run_clicked:
        if run_type.startswith("Multi-Size"):
            parsed_sizes, err_msg = parse_input_sizes(sizes_text)
            if err_msg or parsed_sizes is None:
                st.error(err_msg or "Daftar ukuran input tidak valid.")
                st.stop()

            with st.spinner("Menjalankan Multi-Size Benchmark..."):
                df_primary = run_multi_size_benchmark(
                    input_sizes=parsed_sizes,
                    scenario=scenario_key,
                    mode=mode_key,
                    repetitions=repetitions,
                    df=bundle.df,
                )
                df_all: pd.DataFrame | None = None
                if include_all_scenarios:
                    df_all = run_all_scenarios_benchmark(
                        input_sizes=parsed_sizes,
                        mode=mode_key,
                        repetitions=repetitions,
                        df=bundle.df,
                    )

            st.session_state["last_result"] = {
                "run_type": "multi",
                "scenario_key": scenario_key,
                "scenario_label": SCENARIO_LABELS[scenario_key],
                "mode_key": mode_key,
                "repetitions": repetitions,
                "df_primary": df_primary,
                "df_all": df_all,
            }
        else:
            with st.spinner(f"Menjalankan Single Run untuk n = {single_n:,}..."):
                single_res = run_single_benchmark(
                    n=single_n,
                    scenario=scenario_key,
                    mode=mode_key,
                    repetitions=repetitions,
                    df=bundle.df,
                    sample_limit=10,
                )

            st.session_state["last_result"] = {
                "run_type": "single",
                "scenario_key": scenario_key,
                "scenario_label": SCENARIO_LABELS[scenario_key],
                "mode_key": mode_key,
                "repetitions": repetitions,
                "single_res": single_res,
            }

    result_state = st.session_state.get("last_result")
    if result_state is None:
        st.info(
            "Atur parameter pengujian di **sidebar** sebelah kiri, lalu klik **Jalankan Benchmark** "
            "untuk melihat tabel perbandingan *running time* dan grafik pertumbuhan."
        )
        return

    # Tampilkan hasil benchmark
    if result_state["run_type"] == "multi":
        df_primary: pd.DataFrame = result_state["df_primary"]
        df_all_opt: pd.DataFrame | None = result_state["df_all"]
        res_mode: str = result_state["mode_key"]
        res_scenario_label: str = result_state["scenario_label"]

        tab_names = ["Tabel & Grafik Skenario Terpilih"]
        if df_all_opt is not None:
            tab_names.append("Perbandingan Best vs Average vs Worst Case")

        tabs = st.tabs(tab_names)

        with tabs[0]:
            st.subheader(f"Tabel Perbandingan Running Time — {res_scenario_label}")
            display_df = format_benchmark_table(df_primary, time_unit=time_unit)
            st.dataframe(display_df, width="stretch", hide_index=True)

            csv_bytes = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Unduh Tabel Hasil (.csv)",
                data=csv_bytes,
                file_name=f"benchmark_{result_state['scenario_key']}.csv",
                mime="text/csv",
            )

            st.subheader("Grafik Pertumbuhan Running Time")
            fig_plotly = build_plotly_single_scenario_chart(
                df_raw=df_primary,
                scenario_label=res_scenario_label,
                mode=res_mode,
                time_unit=time_unit,
            )
            st.plotly_chart(fig_plotly, width="stretch")

            png_bytes = build_matplotlib_single_scenario_png(
                df_raw=df_primary,
                scenario_label=res_scenario_label,
                mode=res_mode,
                time_unit=time_unit,
            )
            st.download_button(
                label="Unduh Grafik Resolusi Tinggi (.png)",
                data=png_bytes,
                file_name=f"grafik_{result_state['scenario_key']}.png",
                mime="image/png",
            )

        if df_all_opt is not None and len(tabs) > 1:
            with tabs[1]:
                st.subheader("Perbandingan Running Time: Best vs Average vs Worst Case")
                fig_all = build_plotly_all_scenarios_chart(
                    df_all=df_all_opt,
                    mode=res_mode,
                    time_unit=time_unit,
                )
                st.plotly_chart(fig_all, width="stretch")

                png_all_bytes = build_matplotlib_all_scenarios_png(
                    df_all=df_all_opt,
                    mode=res_mode,
                    time_unit=time_unit,
                )
                st.download_button(
                    label="Unduh Grafik 3 Skenario (.png)",
                    data=png_all_bytes,
                    file_name="grafik_best_average_worst.png",
                    mime="image/png",
                )

                st.subheader("Tabel Gabungan 3 Skenario")
                display_all_df = format_benchmark_table(df_all_opt, time_unit=time_unit)
                st.dataframe(display_all_df, width="stretch", hide_index=True)

                csv_all_bytes = display_all_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Unduh Tabel Gabungan (.csv)",
                    data=csv_all_bytes,
                    file_name="benchmark_all_scenarios.csv",
                    mime="text/csv",
                )

    else:
        single_res: dict[str, Any] = result_state["single_res"]
        unit_suffix = "µs" if time_unit == "us" else "ms"
        iter_val = single_res[f"iterative_{time_unit}"]
        rec_val = single_res[f"recursive_{time_unit}"]

        st.subheader(
            f"Hasil Uji Tunggal (n = {single_res['n']:,}) — {single_res['scenario_label']}"
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            f"Waktu Iteratif ({unit_suffix})",
            f"{iter_val:.4f}" if iter_val is not None else "-",
        )
        m2.metric(
            f"Waktu Rekursif ({unit_suffix})",
            f"{rec_val:.4f}" if rec_val is not None else "-",
        )
        m3.metric("Perbandingan Kecepatan", single_res["speedup_label"])
        m4.metric("Rata-rata Langkah Modulo", f"{single_res['avg_steps']:.2f}")

        summary_df = format_benchmark_table(
            pd.DataFrame([{k: v for k, v in single_res.items() if k != "samples"}]),
            time_unit=time_unit,
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)

        st.subheader("10 Sampel Pertama Penyederhanaan Rasio Kapasitas Antar Rute")
        samples_df = pd.DataFrame(single_res["samples"])
        st.dataframe(samples_df, width="stretch", hide_index=True)

        csv_samples = samples_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Unduh Sampel Rasio (.csv)",
            data=csv_samples,
            file_name=f"sampel_rasio_n{single_res['n']}_{single_res['scenario']}.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
