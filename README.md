# Benchmark rasio rute Euclidean (Tubes AKA Topik 8)

Aplikasi Streamlit untuk menguji dan membandingkan waktu eksekusi algoritma Euclidean versi iteratif dan rekursif pada studi kasus penyederhanaan rasio kapasitas rute pengiriman menggunakan dataset Amazon Delivery.

## Ruang lingkup

Perhitungan FPB ditulis manual pada `gcd_iterative` dan `gcd_recursive` tanpa memakai `math.gcd` (fungsi bawaan Python tersebut hanya dipakai sebagai pembanding di unit test). Timer menggunakan `time.perf_counter_ns()` dan hanya mengukur loop eksekusi algoritma atas pasangan bilangan bulat yang sudah disiapkan di memori.

Tiga skenario uji yang tersedia:
- Best Case ($\Omega(1)$), pasangan kelipatan langsung ($a \bmod b = 0$) yang selesai dalam satu operasi modulo.
- Average Case, pasangan volume pesanan per rute `(Order_Date, Area, Vehicle)` serta nilai `Delivery_Time` valid dari `data/amazon_delivery.csv`.
- Worst Case ($O(\log(\min(a, b)))$), pasangan bilangan Fibonacci berurutan $(F_k, F_{k-1})$ sesuai Teorema Lamé.

Hasil pengukuran ditampilkan dalam bentuk tabel perbandingan (dapat diunduh sebagai `.csv`) dan grafik pertumbuhan waktu eksekusi (interaktif di browser serta dapat diunduh sebagai `.png` 300 DPI).

## Struktur direktori

```text
tubes-aka-euclidean/
├── app.py                  # Antarmuka Streamlit
├── requirements.txt        # Daftar paket Python
├── pytest.ini              # Konfigurasi path pytest
├── README.md               # Panduan singkat proyek
├── data/
│   └── amazon_delivery.csv # Dataset pengiriman Amazon
├── src/
│   ├── algorithms.py       # gcd_iterative, gcd_recursive, simplify_ratio
│   ├── data_loader.py      # Pembacaan CSV dan pembuat pasangan uji
│   └── benchmark.py        # Pengukuran waktu eksekusi
└── tests/
    └── test_algorithms.py  # Unit test algoritma, loader, dan benchmark
```

## Cara menjalankan

1. Buat dan aktifkan virtual environment (Python 3.10+):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Pasang dependensi:
   ```powershell
   pip install -r requirements.txt
   ```

3. Jalankan seluruh unit test:
   ```powershell
   pytest -v
   ```

4. Jalankan aplikasi:
   ```powershell
   streamlit run app.py
   ```
