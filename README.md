# RAM Price Prediction 

> **"Kapan Harga RAM Turun? Pemodelan Siklus Harga dan Narasi Pasar AI Menggunakan Singular Value Decomposition (SVD) dan Dekomposisi QR"**  
> Vinsensius Juan Setiady — Teknik Informatika, STEI ITB

## Penjelasan Singkat

Proyek ini memprediksi harga mingguan RAM **32 GB DDR% (USD)** dengan membuat suatu model berbasis aljabar linier yang menggabungkan data riwayat harga historis dengan data narasi berita industri AI/semikonduktor. Model dibuat berdasarkan teknik-teknik dalam aljabar linier yang terdiri dari:

1. **Singular Spectrum Analysis (SSA):** menyusun deret harga menjadi matriks lintasan Hankel, mendekomposisi dengan SVD, dan merekonstruksi tren utama lewat rata-rata anti-diagonal (*Hankelization*).
2. **Smooth TF-IDF & Latent Semantic Analysis (LSA):** mengubah kumpulan berita mingguan (hasil *light stemming* berbasis aturan) menjadi matriks *term-document* berbobot *smooth* TF-IDF (`min_df = 2`, normalisasi L2), lalu mereduksi dimensinya ke $k$ sumbu laten menggunakan *Truncated SVD*.
3. **Direct Multi-Step ARX & Dekomposisi QR Teratur:** melatih model regresi linier terpisah untuk setiap horizon $h = 1 \dots 12$ minggu dengan *z-score standardization*, penalti *ridge* (intersep tidak dipenalti), dekomposisi QR tereduksi (Householder), dan substitusi mundur.
4. **Backtesting *Expanding Window*:** seluruh kamus TF-IDF, bobot IDF, basis LSA, dekomposisi SSA, dan standardisasi hanya di-*fit* memakai data hingga batas waktu evaluasi $t_j$ untuk mencegah kebocoran data (*data leakage*).

## Struktur Folder

```text
RAM-Price-Prediction/
├── src/
│   ├── scrape_hn.py                  # Pengambilan berita Algolia HN API & penyelarasan mingguan
│   ├── scrape_data.py                # Pengambilan data riwayat harga Pangoly
│   └── model_pipeline.py             # Pipeline SSA + TF-IDF/LSA + ARX-QR, backtest, & plot
├── data/
│   ├── pangoly_32gb_ddr5_daily.csv   # Data harian harga rata-rata 32 GB DDR5 (USD)
│   ├── hn_stories_filtered.csv       # Story Hacker News yang lolos filter relevansi
│   └── dataset_mingguan.csv          # Dataset gabungan mingguan (W-SUN, 239 minggu penuh)
├── docs/
│   └──13525093_Vinsensius Juan Setiady_Kapan Harga RAM Turun_ Pemodelan Siklus Harga dan Narasi Pasar AI Menggunakan Singular Value Decomposition (SVD) dan Dekomposisi QR.docx.pdf   # Hasil makalah
├── outputs/
│   ├── grid_search_val_2025.csv      # Hasil grid search 60 kombinasi pada validasi 2025
│   ├── metrics_test_2026.csv         # Skor RMSE, MAPE, dan DA uji 2026 (h = 1..12)
│   ├── predictions_test_2026.csv     # Prediksi per titik uji (ARX vs AR)
│   ├── sensitivity_test_2026.csv     # Hasil uji sensitivitas post-hoc (L, r_p, k, q, lambda)
│   ├── lsa_top_terms.csv             # Bobot istilah dominan pada 5 sumbu laten LSA
│   ├── scenario_forecast_2027.csv    # Proyeksi 12 minggu ke depan & simulasi skenario
│   └── fig1..fig6_*.png              # Grafik hasil dekomposisi, backtest, skenario, sensitivitas
├── README.md
└── .gitignore
```

## Requirements (Dependensi)

- **Python** 3.9 atau lebih baru
- Pustaka inti untuk `src/model_pipeline.py`: `numpy`, `pandas`, `matplotlib`
- Pustaka tambahan untuk `src/scrape_hn.py`: `requests` *(sesuaikan bila memakai skrip scraper Pangoly terpisah)*


Instalasi menggunakan *virtual environment*:

```bash
git clone [https://github.com/](https://github.com/)<username>/RAM-Price-Prediction.git
cd RAM-Price-Prediction

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Cara Menjalankan Model

```bash
python src/model_pipeline.py
```

## Sumber Data

- **Harga Historis RAM 32 GB DDR5 (USD):** Pangoly, *"Hardware price trends - 32GB DDR5 memory"* — <https://pangoly.com/en/price-trends/ram/32gb-ddr5> (diakses 21 Des. 2026). Rentang harian: `2022-05-22` s.d. `2026-12-22` (1.676 hari tanpa nilai kosong), diagregasi ke 239 minggu penuh `W-SUN` tanpa interpolasi.
- **Berita Industri AI & Semikonduktor:** Algolia, *"HN Search API"* — <https://hn.algolia.com/api> (sesuaikan tanggal akses dengan tanggal unduh). Pencarian judul menggunakan 33 kueri menghasilkan 38.737 *story* unik; setelah penyaringan relevansi (`min_points = 0`) diperoleh 1.496 *story* (1.490 berada di rentang 239 minggu penuh).