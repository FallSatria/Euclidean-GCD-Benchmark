# Product Requirements Document (PRD)

**Nama Proyek:** Euclidean Route Ratio Benchmarker (Tubes AKA — Topik 8)  
**Target Eksekusi:** Agentic IDE (Antigravity)  
**Tech Stack:** Python 3.10+, Streamlit, Pandas, Plotly (atau Matplotlib), Pytest

## 1. Pernyataan Masalah & Tujuan

Aplikasi ini dibangun untuk memenuhi Tugas Besar mata kuliah **Analisis Kompleksitas Algoritma (AKA)** Semester Ganjil 2026/2027 (Topik 8). Tujuannya adalah membuktikan secara empiris dan visual perbedaan efisiensi waktu eksekusi (*running time*) antara **Algoritma Euclidean Iteratif** dan **Algoritma Euclidean Rekursif** dalam menyelesaikan studi kasus logistik: **menyederhanakan rasio kapasitas pengiriman antar rute** berdasarkan *Amazon Delivery Dataset* (Kaggle).

Aplikasi harus memenuhi seluruh 5 fitur wajib dari deskripsi tugas sekaligus kriteria nilai tertinggi (*Sangat Mampu > 85*) pada rubrik penilaian, khususnya pengujian variasi ukuran masukan ($n$) yang mencakup **Best Case**, **Average Case (Data Riil)**, dan **Worst Case (Teorema Lamé)**.

## 2. Batasan Ruang Lingkup (*Scope Boundaries*)

### In-Scope (Wajib Dibangun)
- Implementasi manual murni Algoritma Euclidean (FPB/GCD) dalam dua versi: **Iteratif** dan **Rekursif** (beserta penghitung jumlah langkah/operasi modulo).
- Pemrosesan data dari file `data/amazon_delivery.csv` (dibaca otomatis dari folder `data/` atau diunggah via UI) untuk membentuk pasangan kapasitas rute $(a, b)$ yang akan disederhanakan rasionya ($a:b \rightarrow \frac{a}{g}:\frac{b}{g}$).
- Modul *benchmarking* multi-ukuran input ($n$) untuk 3 skenario: **Average Case (Dataset Amazon)**, **Best Case**, dan **Worst Case**.
- Antarmuka web interaktif berbasis **Streamlit** dengan tabel perbandingan *running time* dan grafik pertumbuhan waktu eksekusi.
- Fitur ekspor/unduh hasil tabel (`.csv`) dan grafik (`.png`) untuk kebutuhan penyusunan laporan Tubes.
- *Unit test* otomatis menggunakan `pytest` untuk memverifikasi kesamaan hasil iteratif dan rekursif.

### Out-of-Scope (Dilarang Dibangun)
- **Bukan Machine Learning:** Dilarang menambahkan model prediksi, *training*, `scikit-learn`, `tensorflow`, atau analisis regresi pada dataset.
- **Tidak ada infrastruktur berat:** Tanpa database (SQL/NoSQL), tanpa autentikasi/login, tanpa REST API terpisah, dan tanpa *microservices*.
- **Dilarang memakai `math.gcd` untuk komputasi inti:** Fungsi `math.gcd` hanya boleh digunakan di dalam *unit test* sebagai pembanding kebenaran output.

## 3. Kebutuhan Fungsional (*Functional Requirements*)

### FR-1: Antarmuka Utama & Navigasi
- Menampilkan judul aplikasi, ringkasan studi kasus (Algoritma Euclidean pada *Amazon Delivery Dataset*), dan panel kontrol di *sidebar* untuk mengatur parameter pengujian.
- Menampilkan status dataset: apakah menggunakan file `data/amazon_delivery.csv` (bawaan folder `data/` atau hasil unggahan user) atau mode *fallback* (data sintetis terstruktur jika file CSV belum tersedia, disertai peringatan jelas di UI).

### FR-2: Pemetaan Dataset & Generator Skenario Uji
Aplikasi membentuk daftar $n$ pasangan bilangan bulat positif $(a, b)$ sesuai skenario yang dipilih user:
1. **Average Case (Data Riil Amazon):** Membaca `data/amazon_delivery.csv`, membersihkan nilai kosong/nol, lalu membentuk pasangan kapasitas rute $(a, b)$ secara deterministik (misalnya dari agregasi volume order per rute `(Order_Date, Area)` atau `(Area, Vehicle)` dan/atau pasangan nilai `Delivery_Time` integer valid saat $n$ melebihi jumlah kombinasi rute unik).
2. **Best Case ($\Omega(1)$):** Menghasilkan $n$ pasangan $(a, b)$ di mana $a$ adalah kelipatan langsung dari $b$ ($a \bmod b = 0$), sehingga algoritma berhenti dalam 1 langkah.
3. **Worst Case ($O(\log(\min(a, b)))$ — Teorema Lamé):** Menghasilkan $n$ pasangan bilangan Fibonacci berurutan $(F_k, F_{k-1})$ sehingga hasil bagi selalu 1 dan jumlah langkah mencapai batas maksimum teoretis.

### FR-3: Pemilihan Mode Algoritma
User dapat memilih salah satu dari tiga opsi eksekusi:
- **Iteratif saja**
- **Rekursif saja**
- **Bandingkan Keduanya (Iteratif vs Rekursif)** *(default)*

### FR-4: Pengaturan Ukuran Input (*Input Size* $n$)
User dapat menentukan:
- **Mode Pengujian Kurva (*Multi-Size Benchmark*):** Memilih daftar variasi $n$ sekaligus (default preset: `10, 50, 100, 500, 1000, 5000, 10000`, dapat diedit oleh user) untuk langsung membentuk tabel dan grafik pertumbuhan.
- **Mode Uji Tunggal (*Single Run*):** Memasukkan satu angka $n$ tertentu (rentang `1` hingga `40000`) untuk melihat contoh detail penyederhanaan rasio antar rute (misal 10 sampel pertama: Rute A, Rute B, GCD, Rasio Awal, Rasio Sederhana).
- **Jumlah Pengulangan (*Repetitions*):** Slider/input jumlah pengulangan eksekusi per ukuran $n$ (default `5`, rentang `1–20`) untuk merata-ratakan *running time* agar bebas *noise* sistem.

### FR-5: Tabel Perbandingan *Running Time*
Menampilkan tabel terstruktur menggunakan `st.dataframe` dengan kolom:
- Ukuran Input ($n$)
- Skenario Uji (Best / Average / Worst)
- Rata-rata Waktu Iteratif ($\mu s$ atau $ms$)
- Rata-rata Waktu Rekursif ($\mu s$ atau $ms$)
- Selisih Waktu & Rasio Kecepatan (misal: `Iteratif 1.45x lebih cepat`)
- Rata-rata Jumlah Langkah / Operasi Modulo
- Tombol unduh tabel dalam format `.csv`.

### FR-6: Visualisasi Grafik *Running Time*
- Menampilkan *line chart* interaktif (sumbu X = Ukuran Input $n$, sumbu Y = Rata-rata *Running Time*) yang membandingkan garis **Iteratif** vs **Rekursif** secara jelas dengan legenda, label sumbu, dan *grid*.
- Menyediakan opsi melihat grafik perbandingan *Best vs Average vs Worst Case*.
- Menyediakan tombol unduh grafik beresolusi tinggi (`.png`) agar siap dimasukkan ke laporan Tubes.

## 4. Arsitektur & Batasan Teknis (Panduan Pengembangan di Antigravity)

### 4.1 Struktur Direktori
```text
tubes-aka-euclidean/
├── PRD.md                  # Dokumen spesifikasi ini
├── app.py                  # Entry point UI Streamlit (hanya tampilan & state)
├── requirements.txt        # Daftar dependensi minimal
├── README.md               # Cara instalasi & menjalankan aplikasi
├── data/
│   └── amazon_delivery.csv # Dataset Kaggle (sudah tersedia di folder data/)
├── src/
│   ├── algorithms.py       # gcd_iterative, gcd_recursive, simplify_ratio
│   ├── data_loader.py      # Load CSV, validasi kolom, generator Best/Avg/Worst
│   └── benchmark.py        # Runner pengukuran waktu presisi tinggi & agregasi
└── tests/
    └── test_algorithms.py  # Unit test validasi output vs math.gcd & edge cases
```

### 4.2 Spesifikasi Teknis & Performa
- **Presisi Timer:** Wajib menggunakan `time.perf_counter_ns()` (bukan `time.time()`) agar pengukuran tetap akurat pada $n$ kecil. Konversi ke mikrodetik ($\mu s$) atau milidetik ($ms$) dilakukan di tahap tampilan.
- **Isolasi Pengukuran:** Proses *parsing* CSV dan pembuatan pasangan $(a, b)$ **tidak boleh** ikut dihitung dalam durasi *running time*. Timer hanya membungkus *loop* eksekusi algoritma Euclidean atas $n$ pasangan data yang sudah siap di memori.
- **Kontrak Fungsi Inti (`src/algorithms.py`):**
  - `gcd_iterative(a: int, b: int) -> tuple[int, int]` mengembalikan `(gcd_value, step_count)`.
  - `gcd_recursive(a: int, b: int) -> tuple[int, int]` mengembalikan `(gcd_value, step_count)`.
  - `simplify_ratio(a: int, b: int, method: str) -> dict` mengembalikan nilai awal, FPB, rasio sederhana, dan jumlah langkah.
- **Dependensi Minimal (`requirements.txt`):** Cukup `streamlit`, `pandas`, `plotly` (atau `matplotlib`), dan `pytest`.
- **Caching Streamlit:** Gunakan `@st.cache_data` untuk pembacaan file `data/amazon_delivery.csv` agar aplikasi tetap responsif saat user mengganti parameter $n$.

## 5. Kriteria Penerimaan (*Acceptance Criteria*) & *Edge Cases*

### Acceptance Criteria
1. **Validitas Algoritma:** Untuk semua pasangan uji (termasuk *Best*, *Average*, *Worst Case*), `gcd_iterative(a, b)[0] == gcd_recursive(a, b)[0] == math.gcd(a, b)` dan jumlah langkah keduanya konsisten.
2. **Kelengkapan 5 Fitur Wajib:** User dapat memilih mode algoritma, mengubah *input size* $n$, melihat tabel perbandingan, dan melihat grafik *running time* dalam satu alur tanpa error.
3. **Kualitas Pengukuran:** Pada $n \ge 100$, nilai *running time* terukur $> 0$ (tidak tampil `0.0000` karena presisi rendah) dan grafik menunjukkan tren pertumbuhan yang logis.
4. **Ketahanan Tanpa File Lokal:** Jika `data/amazon_delivery.csv` tidak ditemukan, aplikasi tetap berjalan lancar dengan fitur *file uploader* dan opsi data *fallback*.

### Penanganan *Edge Cases*
- **Input $0$ atau negatif:** Validasi input agar nilai negatif dikonversi dengan `abs()`, jika salah satu $0$ mengembalikan nilai lainnya, dan jika `(0, 0)` ditangani dengan pesan error yang jelas tanpa *crash*.
- **Nilai $n$ tidak valid / kosong:** Validasi form di Streamlit sebelum tombol "Jalankan Benchmark" dieksekusi (mencegah $n \le 0$ atau teks non-numerik).
- **Baris CSV rusak / *missing values*:** Filter baris dengan nilai `NaN` atau non-positif saat *preprocessing* di `data_loader.py`.

## 6. Instruksi Handoff untuk Agent di Antigravity

Eksekusi proyek ini secara bertahap dengan urutan berikut:
1. Buat struktur folder dan `requirements.txt` terlebih dahulu.
2. Implementasikan `src/algorithms.py`, `src/data_loader.py`, dan `src/benchmark.py` dengan kode yang bersih, terketik (*type hints*), dan terdokumentasi singkat.
3. Tulis `tests/test_algorithms.py` dan jalankan `pytest` untuk memastikan seluruh tes lolos sebelum membangun UI.
4. Bangun `app.py` menggunakan Streamlit sesuai FR-1 sampai FR-6.
5. Verifikasi aplikasi dengan menjalankannya (`streamlit run app.py`) menggunakan dataset asli `data/amazon_delivery.csv` dan pastikan tidak ada *runtime error* maupun *warning* depresiasi pada skenario Best, Average, dan Worst Case.
