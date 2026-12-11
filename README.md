# Euclidean Route Ratio Benchmarker (Tubes AKA — Topik 8)

Aplikasi web interaktif berbasis **Streamlit** untuk membandingkan efisiensi waktu eksekusi (*running time*) antara **Algoritma Euclidean Iteratif** dan **Algoritma Euclidean Rekursif** dalam studi kasus penyederhanaan rasio kapasitas pengiriman antar rute menggunakan *Amazon Delivery Dataset*.

## Fitur Utama

- **Implementasi Murni Algoritma Euclidean:** `gcd_iterative` dan `gcd_recursive` ditulis manual tanpa `math.gcd`, lengkap dengan penghitung jumlah langkah operasi modulo (`step_count`) dan fungsi `simplify_ratio`.
- **3 Skenario Kompleksitas:**
  - **Best Case ($\Omega(1)$):** Pasangan kelipatan langsung ($a \bmod b = 0$, selesai 1 langkah).
  - **Average Case (Data Riil Amazon):** Pasangan volume rute teragregasi `(Order_Date, Area, Vehicle)` dan `Delivery_Time` valid dari `data/amazon_delivery.csv`.
  - **Worst Case ($O(\log(\min(a, b)))$ — Teorema Lamé):** Pasangan bilangan Fibonacci berurutan $(F_k, F_{k-1})$.
- **Pengukuran Presisi Tinggi & Terisolasi:** Menggunakan `time.perf_counter_ns()` hanya pada *loop* eksekusi algoritma (parsing CSV dan pembuatan pasangan di luar timer), dengan pengulangan (*repetitions*) 1–20 kali.
- **Visualisasi & Ekspor Laporan:** Tabel `st.dataframe` + unduh `.csv`, grafik interaktif Plotly + unduh gambar resolusi tinggi `.png` (300 DPI), serta mode perbandingan *Best vs Average vs Worst Case*.

## Struktur Proyek

```text
tubes-aka-euclidean/
├── app.py                  # Entry point UI Streamlit
├── requirements.txt        # Dependensi minimal
├── pytest.ini              # Konfigurasi pytest
├── README.md               # Dokumentasi proyek
├── data/
│   └── amazon_delivery.csv # Dataset Kaggle
├── src/
│   ├── algorithms.py       # gcd_iterative, gcd_recursive, simplify_ratio
│   ├── data_loader.py      # Load CSV, validasi kolom, generator Best/Avg/Worst
│   └── benchmark.py        # Runner pengukuran waktu presisi tinggi
└── tests/
    └── test_algorithms.py  # Unit test validasi vs math.gcd & edge cases
```

## Instalasi & Menjalankan Aplikasi

1. **Buat dan aktifkan virtual environment (Python 3.10+):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Instal dependensi:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Jalankan unit test (`pytest`):**
   ```powershell
   pytest -v
   ```

4. **Jalankan aplikasi Streamlit:**
   ```powershell
   streamlit run app.py
   ```
