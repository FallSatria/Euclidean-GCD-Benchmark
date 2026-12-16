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

# Backend non-interaktif agar render PNG aman dijalankan tanpa window GUI
matplotlib.use("Agg")

DEFAULT_PRESET_SIZES = "10, 50, 100, 500, 1000, 5000, 10000"

MODE_LABELS: dict[str, str] = {
    "both": "Iteratif vs rekursif",
    "iterative": "Iteratif saja",
    "recursive": "Rekursif saja",
}

RUN_TYPE_LABELS: dict[str, str] = {
    "multi": "Kurva multi-ukuran",
    "single": "Uji tunggal (sampel rute)",
}

UNIT_LABELS: dict[str, str] = {
    "us": "Mikrodetik (µs)",
    "ms": "Milidetik (ms)",
}

# Warna dipilih dengan kontras >= 5.0:1 di atas kanvas putih (#ffffff)
SCENARIO_COLORS: dict[str, str] = {
    "best": "#15803d",
    "average": "#1d4ed8",
    "worst": "#b91c1c",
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
    tokens = [tok.strip() for tok in raw_text.split(",") if tok.strip()]
    if not tokens:
        return None, "Masukkan minimal satu ukuran input bulat positif, dipisahkan koma."

    parsed: list[int] = []
    for tok in tokens:
        if not tok.isdigit():
            return None, f"Nilai '{tok}' tidak valid. Gunakan angka bulat positif seperti 10, 50, 100."
        val = int(tok)
        if not (1 <= val <= 40000):
            return None, f"Ukuran input n={val} berada di luar batas 1 sampai 40.000."
        parsed.append(val)

    return sorted(set(parsed)), None


def format_benchmark_table(df_raw: pd.DataFrame, time_unit: str) -> pd.DataFrame:
    unit_suffix = "µs" if time_unit == "us" else "ms"
    iter_col = f"iterative_{time_unit}"
    rec_col = f"recursive_{time_unit}"
    diff_col = f"diff_{time_unit}"

    rows: list[dict[str, Any]] = []
    for row in df_raw.itertuples(index=False):
        iter_val = getattr(row, iter_col)
        rec_val = getattr(row, rec_col)
        diff_val = getattr(row, diff_col)
        rows.append(
            {
                "Ukuran input (n)": int(row.n),
                "Skenario": row.scenario_label,
                f"Waktu iteratif ({unit_suffix})": round(float(iter_val), 4) if pd.notna(iter_val) else None,
                f"Waktu rekursif ({unit_suffix})": round(float(rec_val), 4) if pd.notna(rec_val) else None,
                f"Selisih ({unit_suffix})": round(float(diff_val), 4) if pd.notna(diff_val) else None,
                "Perbandingan": row.speedup_label,
                "Rata-rata langkah modulo": round(float(row.avg_steps), 2),
            }
        )
    return pd.DataFrame(rows)


def _extract_chart_series(
    df: pd.DataFrame,
    mode: str,
    time_unit: str,
    multi_scenario: bool,
) -> list[dict[str, Any]]:
    iter_col = f"iterative_{time_unit}"
    rec_col = f"recursive_{time_unit}"
    series: list[dict[str, Any]] = []

    if multi_scenario:
        groups = [
            (key, df[df["scenario"] == key], f"{key.capitalize()} Case", SCENARIO_COLORS[key])
            for key in ("best", "average", "worst")
        ]
    else:
        groups = [("single", df, "Euclidean", "#1d4ed8")]

    for _, sub, prefix, base_color in groups:
        if sub.empty:
            continue
        if mode in {"iterative", "both"} and sub[iter_col].notna().any():
            label = f"{prefix} (iteratif)" if multi_scenario else "Euclidean iteratif"
            series.append(
                {
                    "label": label,
                    "x": sub["n"],
                    "y": sub[iter_col],
                    "color": base_color,
                    "recursive": False,
                }
            )
        if mode in {"recursive", "both"} and sub[rec_col].notna().any():
            label = f"{prefix} (rekursif)" if multi_scenario else "Euclidean rekursif"
            rec_color = base_color if multi_scenario else "#b91c1c"
            series.append(
                {
                    "label": label,
                    "x": sub["n"],
                    "y": sub[rec_col],
                    "color": rec_color,
                    "recursive": True,
                }
            )
    return series


def build_plotly_chart(
    df: pd.DataFrame,
    title: str,
    mode: str,
    time_unit: str,
    multi_scenario: bool = False,
) -> go.Figure:
    unit_suffix = "µs" if time_unit == "us" else "ms"
    fig = go.Figure()

    for item in _extract_chart_series(df, mode, time_unit, multi_scenario):
        is_rec = item["recursive"]
        fig.add_trace(
            go.Scatter(
                x=item["x"],
                y=item["y"],
                mode="lines+markers",
                name=item["label"],
                line={
                    "color": item["color"],
                    "width": 2.4 if is_rec else 2.8,
                    "dash": "dash" if is_rec else "solid",
                },
                marker={
                    "size": 7,
                    "symbol": "diamond" if is_rec else "circle",
                },
            )
        )

    fig.update_layout(
        title={"text": title, "font": {"color": "#111827", "size": 16}},
        xaxis_title="Ukuran input (n pasangan rute)",
        yaxis_title=f"Rata-rata waktu eksekusi ({unit_suffix})",
        hovermode="x unified",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"color": "#111827"},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "font": {"color": "#111827"},
        },
        xaxis={"showgrid": True, "gridcolor": "#e5e7eb", "linecolor": "#d1d5db"},
        yaxis={"showgrid": True, "gridcolor": "#e5e7eb", "linecolor": "#d1d5db"},
        margin={"l": 60, "r": 30, "t": 75, "b": 60},
    )
    return fig


def build_matplotlib_png(
    df: pd.DataFrame,
    title: str,
    mode: str,
    time_unit: str,
    multi_scenario: bool = False,
) -> bytes:
    unit_suffix = "µs" if time_unit == "us" else "ms"
    figsize = (10, 5.5) if multi_scenario else (9, 5)
    fig, ax = plt.subplots(figsize=figsize, dpi=300)

    for item in _extract_chart_series(df, mode, time_unit, multi_scenario):
        is_rec = item["recursive"]
        ax.plot(
            item["x"],
            item["y"],
            marker="D" if is_rec else "o",
            linewidth=2.0 if is_rec else 2.2,
            linestyle="--" if is_rec else "-",
            color=item["color"],
            label=item["label"],
        )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Ukuran input (n pasangan rute)", fontsize=10)
    ax.set_ylabel(f"Rata-rata waktu eksekusi ({unit_suffix})", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(frameon=True, fontsize=8.5 if multi_scenario else 9.5, ncol=2 if multi_scenario else 1)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300)
    plt.close(fig)
    return buf.getvalue()


def main() -> None:
    st.set_page_config(
        page_title="Benchmark rasio rute Euclidean",
        page_icon=":material/analytics:",
        layout="wide",
    )

    st.sidebar.header("Pengaturan uji")
    uploaded_file = st.sidebar.file_uploader(
        "File CSV pengiriman (opsional)",
        type=["csv"],
        key="csv_upload",
        help="Kosongkan untuk memakai data/amazon_delivery.csv secara otomatis.",
    )

    try:
        if uploaded_file is not None:
            bundle = _load_uploaded_dataset_cached(uploaded_file.getvalue(), uploaded_file.name)
        else:
            bundle = _load_local_dataset_cached(str(DEFAULT_DATA_PATH))
    except Exception as exc:
        st.error(f"Gagal membaca file CSV: {exc}")
        st.stop()

    mode_key = st.sidebar.radio(
        "Mode algoritma",
        options=list(MODE_LABELS.keys()),
        format_func=MODE_LABELS.__getitem__,
        key="algo_mode",
    )
    scenario_key = st.sidebar.selectbox(
        "Skenario data",
        options=list(SCENARIO_LABELS.keys()),
        format_func=SCENARIO_LABELS.__getitem__,
        key="scenario",
    )
    run_type = st.sidebar.radio(
        "Jenis pengujian",
        options=list(RUN_TYPE_LABELS.keys()),
        format_func=RUN_TYPE_LABELS.__getitem__,
        key="run_type",
    )
    repetitions = st.sidebar.slider(
        "Pengulangan per ukuran n",
        min_value=1,
        max_value=20,
        value=5,
        key="repetitions",
        help="Waktu eksekusi dirata-ratakan dari seluruh pengulangan untuk menekan fluktuasi sistem.",
    )
    time_unit = st.sidebar.selectbox(
        "Satuan waktu",
        options=list(UNIT_LABELS.keys()),
        format_func=UNIT_LABELS.__getitem__,
        key="time_unit",
    )

    sizes_text = DEFAULT_PRESET_SIZES
    include_all_scenarios = True
    single_n = 1000

    if run_type == "multi":
        sizes_text = st.sidebar.text_input(
            "Daftar ukuran input n",
            value=DEFAULT_PRESET_SIZES,
            key="sizes_text",
            help="Pisahkan dengan koma, rentang 1 sampai 40.000.",
        )
        include_all_scenarios = st.sidebar.checkbox(
            "Bandingkan Best, Average, dan Worst Case sekaligus",
            value=True,
            key="include_all",
        )
    else:
        single_n = int(
            st.sidebar.number_input(
                "Ukuran input n",
                min_value=1,
                max_value=40000,
                value=1000,
                step=100,
                key="single_n",
            )
        )

    run_clicked = st.sidebar.button(
        "Jalankan pengujian",
        type="primary",
        width="stretch",
        key="run_btn",
    )

    st.title("Benchmark rasio rute Euclidean")
    st.caption(
        f"Tugas Besar Analisis Kompleksitas Algoritma (Topik 8). "
        f"Sumber data aktif: {bundle.source_label} ({bundle.valid_rows:,} baris valid dari {bundle.raw_rows:,} baris)."
    )

    if bundle.is_fallback and bundle.warning_message:
        st.warning(bundle.warning_message, icon=":material/warning:")

    with st.expander("Catatan metodologi", expanded=False):
        st.markdown(
            """
            Aplikasi ini membandingkan waktu eksekusi implementasi manual algoritma Euclidean versi iteratif
            dan rekursif saat menyederhanakan rasio kapasitas pengiriman antar rute ($a : b \\rightarrow \\frac{a}{g} : \\frac{b}{g}$).
            Pengukuran menggunakan `time.perf_counter_ns()` yang hanya membungkus loop
            perhitungan FPB atas $n$ pasangan bilangan bulat di memori, terpisah dari pembacaan CSV.

            Tiga skenario uji mencakup Best Case $\\Omega(1)$ dengan pasangan kelipatan langsung ($a \\bmod b = 0$),
            Average Case dari agregasi volume rute dan waktu pengiriman pada dataset Amazon Delivery,
            serta Worst Case $O(\\log(\\min(a, b)))$ berupa pasangan bilangan Fibonacci berurutan sesuai Teorema Lamé.
            """
        )

    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None

    if run_clicked:
        if run_type == "multi":
            parsed_sizes, err_msg = parse_input_sizes(sizes_text)
            if err_msg or parsed_sizes is None:
                st.error(err_msg or "Daftar ukuran input tidak valid.")
                st.stop()

            with st.spinner("Mengukur waktu eksekusi pada berbagai ukuran input..."):
                df_primary = run_multi_size_benchmark(
                    input_sizes=parsed_sizes,
                    scenario=scenario_key,
                    mode=mode_key,
                    repetitions=repetitions,
                    df=bundle.df,
                )
                df_all = (
                    run_all_scenarios_benchmark(
                        input_sizes=parsed_sizes,
                        mode=mode_key,
                        repetitions=repetitions,
                        df=bundle.df,
                    )
                    if include_all_scenarios
                    else None
                )

            st.session_state["last_result"] = {
                "run_type": "multi",
                "scenario_key": scenario_key,
                "scenario_label": SCENARIO_LABELS[scenario_key],
                "mode_key": mode_key,
                "df_primary": df_primary,
                "df_all": df_all,
            }
        else:
            with st.spinner(f"Mengukur waktu eksekusi untuk n = {single_n:,}..."):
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
                "single_res": single_res,
            }

    result_state = st.session_state["last_result"]
    if result_state is None:
        st.info("Belum ada hasil pengujian. Pilih parameter di sidebar lalu klik Jalankan pengujian.")
        return

    if result_state["run_type"] == "multi":
        df_primary = result_state["df_primary"]
        df_all_opt = result_state["df_all"]
        res_mode = result_state["mode_key"]
        res_scenario_key = result_state["scenario_key"]
        res_scenario_label = result_state["scenario_label"]

        tab_labels = ["Skenario terpilih"]
        if df_all_opt is not None:
            tab_labels.append("Perbandingan Best, Average, dan Worst Case")
        tabs = st.tabs(tab_labels)

        with tabs[0]:
            chart_title = f"Pertumbuhan waktu eksekusi: {res_scenario_label}"
            st.subheader(chart_title)
            fig_single = build_plotly_chart(
                df=df_primary,
                title=chart_title,
                mode=res_mode,
                time_unit=time_unit,
                multi_scenario=False,
            )
            st.plotly_chart(
                fig_single,
                theme=None,
                width="stretch",
                alt=f"Tren waktu eksekusi Euclidean seiring pertambahan ukuran input n pada {res_scenario_label}",
            )

            png_single = build_matplotlib_png(
                df=df_primary,
                title=chart_title,
                mode=res_mode,
                time_unit=time_unit,
                multi_scenario=False,
            )
            st.download_button(
                label="Unduh grafik 300 DPI (.png)",
                data=png_single,
                file_name=f"grafik_{res_scenario_key}.png",
                mime="image/png",
                key="dl_png_single",
            )

            st.subheader(f"Tabel perbandingan waktu eksekusi: {res_scenario_label}")
            display_df = format_benchmark_table(df_primary, time_unit=time_unit)
            st.dataframe(
                display_df,
                width="stretch",
                hide_index=True,
                alt=f"Tabel waktu rata-rata dan langkah modulo untuk {res_scenario_label}",
            )
            st.download_button(
                label="Unduh tabel (.csv)",
                data=display_df.to_csv(index=False).encode("utf-8"),
                file_name=f"benchmark_{res_scenario_key}.csv",
                mime="text/csv",
                key="dl_csv_single",
            )

        if df_all_opt is not None and len(tabs) > 1:
            with tabs[1]:
                all_title = "Perbandingan waktu eksekusi: Best, Average, dan Worst Case"
                st.subheader(all_title)
                fig_all = build_plotly_chart(
                    df=df_all_opt,
                    title=all_title,
                    mode=res_mode,
                    time_unit=time_unit,
                    multi_scenario=True,
                )
                st.plotly_chart(
                    fig_all,
                    theme=None,
                    width="stretch",
                    alt="Perbandingan pertumbuhan waktu eksekusi antara Best Case, Average Case, dan Worst Case",
                )

                png_all = build_matplotlib_png(
                    df=df_all_opt,
                    title=all_title,
                    mode=res_mode,
                    time_unit=time_unit,
                    multi_scenario=True,
                )
                st.download_button(
                    label="Unduh grafik tiga skenario (.png)",
                    data=png_all,
                    file_name="grafik_best_average_worst.png",
                    mime="image/png",
                    key="dl_png_all",
                )

                st.subheader("Tabel gabungan tiga skenario")
                display_all_df = format_benchmark_table(df_all_opt, time_unit=time_unit)
                st.dataframe(
                    display_all_df,
                    width="stretch",
                    hide_index=True,
                    alt="Tabel gabungan waktu eksekusi dan langkah modulo untuk Best, Average, dan Worst Case",
                )
                st.download_button(
                    label="Unduh tabel gabungan (.csv)",
                    data=display_all_df.to_csv(index=False).encode("utf-8"),
                    file_name="benchmark_all_scenarios.csv",
                    mime="text/csv",
                    key="dl_csv_all",
                )
    else:
        single_res = result_state["single_res"]
        unit_suffix = "µs" if time_unit == "us" else "ms"
        iter_val = single_res[f"iterative_{time_unit}"]
        rec_val = single_res[f"recursive_{time_unit}"]

        st.subheader(
            f"Hasil uji tunggal (n = {single_res['n']:,}): {single_res['scenario_label']}"
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            f"Waktu iteratif ({unit_suffix})",
            f"{iter_val:.4f}" if iter_val is not None else "-",
        )
        col2.metric(
            f"Waktu rekursif ({unit_suffix})",
            f"{rec_val:.4f}" if rec_val is not None else "-",
        )
        col3.metric("Perbandingan", single_res["speedup_label"])
        col4.metric("Rata-rata langkah modulo", f"{single_res['avg_steps']:.2f}")

        summary_df = format_benchmark_table(
            pd.DataFrame([{k: v for k, v in single_res.items() if k != "samples"}]),
            time_unit=time_unit,
        )
        st.dataframe(
            summary_df,
            width="stretch",
            hide_index=True,
            alt="Ringkasan waktu eksekusi pada pengujian ukuran input tunggal",
        )

        st.subheader("10 sampel pertama penyederhanaan rasio rute")
        samples_df = pd.DataFrame(single_res["samples"])
        st.dataframe(
            samples_df,
            width="stretch",
            hide_index=True,
            alt="Contoh 10 pasangan kapasitas rute beserta FPB dan rasio sederhananya",
        )
        st.download_button(
            label="Unduh sampel rasio (.csv)",
            data=samples_df.to_csv(index=False).encode("utf-8"),
            file_name=f"sampel_rasio_n{single_res['n']}_{single_res['scenario']}.csv",
            mime="text/csv",
            key="dl_csv_samples",
        )


if __name__ == "__main__":
    main()
