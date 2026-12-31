# LAPORAN CODE REVIEW
# SISTEM KLASIFIKASI RATING GAME STEAM BERBASIS KDD DAN MACHINE LEARNING

**Jenis dokumen:** Technical Code Review Report  
**Objek pemeriksaan:** Notebook Python dan aplikasi Streamlit  
**Tanggal review:** 31 Desember 2026  
**Bahasa pemrograman:** Python  
**Framework deployment:** Streamlit  
**Metode penelitian:** Knowledge Discovery in Databases (KDD)  
**Jenis Machine Learning:** Supervised Learning - Multiclass Classification

---

# 1. RINGKASAN EKSEKUTIF

## 1.1 Latar Belakang

Proyek ini merupakan implementasi Machine Learning untuk mengklasifikasikan rating game pada platform Steam menjadi tiga kategori:

1. Negatif
2. Campuran
3. Positif

Model melakukan prediksi berdasarkan karakteristik game yang meliputi harga, diskon, platform, waktu rilis, serta karakteristik judul game.

Proyek menggunakan pendekatan Knowledge Discovery in Databases (KDD) yang mencakup proses:

1. Data Selection
2. Data Preprocessing
3. Data Transformation
4. Data Mining
5. Interpretation/Evaluation
6. Deployment

Hasil pemodelan kemudian diimplementasikan dalam aplikasi berbasis Streamlit sehingga pengguna dapat memasukkan karakteristik game dan memperoleh perkiraan kategori rating.

## 1.2 File yang Direview

| No. | File | Fungsi |
|---|---|---|
| 1 | `klasifikasi_rating_steam_kdd.ipynb` | Eksplorasi data, preprocessing, training, evaluasi, dan penyimpanan model |
| 2 | `app.py` | Aplikasi prediksi rating berbasis Streamlit |
| 3 | `model_steam.joblib` | Artefak model hasil training |
| 4 | `requirements.txt` | Daftar dependensi aplikasi |

Catatan: File model dan requirements merupakan artefak yang diharapkan untuk menjalankan proyek. Keduanya tidak diperiksa secara langsung dalam review ini.

## 1.3 Kesimpulan Umum

Secara arsitektur, proyek sudah memiliki alur Machine Learning yang cukup baik.

Implementasi yang sudah tepat meliputi:

- Pemisahan data training dan testing.
- Penggunaan stratified sampling.
- Perbandingan beberapa algoritma klasifikasi.
- Penggunaan baseline classifier.
- Penggunaan Macro F1 untuk menangani ketidakseimbangan kelas.
- Penggunaan cross-validation.
- Hyperparameter tuning.
- Penggunaan permutation importance.
- Penyimpanan model dengan Joblib.
- Deployment dengan Streamlit.

Area yang perlu diperbaiki:

- Validasi dataset belum menyeluruh.
- Missing value pada fitur numerik dan platform belum ditangani secara eksplisit.
- Fungsi penggabungan rating belum memiliki validasi kategori yang tidak dikenal.
- Cross-validation masih menggunakan tiga fold.
- Pemilihan model dan tuning menggunakan data validasi yang sama sehingga berpotensi menimbulkan selection bias.
- Validasi input aplikasi masih terbatas.
- Penanganan error pemuatan model belum lengkap.
- Informasi metadata model masih terbatas.

---

# 2. KONTEKS DAN ARSITEKTUR SISTEM

## 2.1 Tujuan Sistem

Sistem bertujuan memprediksi kategori rating game Steam berdasarkan atribut yang tersedia.

Model tidak memprediksi rating berdasarkan kualitas gameplay secara langsung, melainkan mempelajari hubungan antara atribut game dan kategori rating pada dataset pelatihan.

Oleh karena itu, hasil prediksi harus dipahami sebagai estimasi berdasarkan pola dataset, bukan penilaian objektif kualitas sebuah game.

## 2.2 Alur Sistem

```text
                  DATASET STEAM
                    games.csv
                       |
                       v
                 DATA SELECTION
              Membaca dan memeriksa data
                       |
                       v
               DATA PREPROCESSING
             - Menghapus duplikasi
             - Memproses tanggal
             - Memperbaiki harga
             - Menggabungkan rating
                       |
                       v
              DATA TRANSFORMATION
             - Ekstraksi fitur numerik
             - Encoding platform
             - Ekstraksi waktu rilis
             - Ekstraksi karakteristik judul
                       |
                       v
                  DATA MINING
             - Dummy Classifier
             - Logistic Regression
             - Decision Tree
             - Random Forest
             - HistGradientBoosting
                       |
                       v
                    EVALUASI
             - Accuracy
             - Balanced Accuracy
             - Macro F1
             - Classification Report
             - Confusion Matrix
             - Feature Importance
                       |
                       v
                 MODEL SELECTION
                       |
                       v
                HYPERPARAMETER
                    TUNING
                       |
                       v
                 MODEL EXPORT
                model_steam.joblib
                       |
                       v
                   STREAMLIT
                   app.py
                       |
                       v
                HASIL PREDIKSI
             Negatif / Campuran / Positif
```

## 2.3 Lingkungan Teknologi

| Teknologi | Fungsi |
|---|---|
| Python | Bahasa pemrograman |
| Pandas | Pengolahan dataset |
| NumPy | Operasi numerik |
| Matplotlib | Visualisasi |
| Seaborn | Visualisasi statistik |
| Scikit-learn | Machine Learning |
| Joblib | Penyimpanan model |
| Streamlit | Deployment aplikasi |

---

# 3. CODE REVIEW NOTEBOOK

File: `klasifikasi_rating_steam_kdd.ipynb`

## 3.1 Data Selection

### Implementasi awal

```python
paths = glob.glob(
    "/kaggle/input/**/games.csv",
    recursive=True
) or glob.glob("games.csv")

assert paths, "games.csv tidak ditemukan."

df = pd.read_csv(paths[0])
```

### Temuan

Kode sudah mendukung pencarian dataset secara otomatis pada lingkungan Kaggle.

Namun, terdapat risiko apabila beberapa dataset memiliki nama file yang sama. Program langsung menggunakan file pertama yang ditemukan.

Selain itu, belum terdapat validasi kolom wajib.

### Keputusan teknis

Mempertahankan pencarian otomatis, tetapi menambahkan validasi file dan struktur dataset.

### Rekomendasi kode

```python
import glob
import pandas as pd

paths = (
    glob.glob("/kaggle/input/**/games.csv", recursive=True)
    or glob.glob("games.csv")
)

if not paths:
    raise FileNotFoundError(
        "Dataset games.csv tidak ditemukan."
    )

if len(paths) > 1:
    print("Dataset ditemukan:")
    for path in paths:
        print(path)

    print("Menggunakan dataset pertama:", paths[0])

df = pd.read_csv(paths[0])

required_columns = [
    "app_id",
    "title",
    "rating",
    "date_release",
    "price_original",
    "price_final",
    "win",
    "mac",
    "linux"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Kolom dataset tidak lengkap: {missing_columns}"
    )

print("Ukuran dataset:", df.shape)
df.info()
```

### Hasil yang diharapkan

- Dataset ditemukan secara terkontrol.
- Kolom wajib diverifikasi.
- Kesalahan struktur dataset dapat diketahui lebih awal.

---

## 3.2 Data Preprocessing

### Implementasi awal

```python
df = df.drop_duplicates(subset="app_id").copy()

df["date_release"] = pd.to_datetime(
    df.date_release,
    errors="coerce"
)

df = df.dropna(
    subset=["date_release", "rating", "title"]
)

bad = df.price_final > df.price_original

df.loc[bad, "price_original"] = (
    df.loc[bad, "price_final"]
)
```

### Temuan

**Temuan 1: Missing value belum ditangani secara menyeluruh.**

Penghapusan missing value hanya dilakukan pada tanggal rilis, rating, dan judul. Fitur harga dan platform juga digunakan dalam proses training.

**Temuan 2: Validasi duplikasi masih terbatas.**

Duplikasi berdasarkan `app_id` dihapus dengan mempertahankan baris pertama. Belum ada pemeriksaan konsistensi antarbaris yang memiliki ID sama.

**Temuan 3: Validasi kategori rating belum lengkap.**

Fungsi awal:

```python
def gabung(r):
    if r == "Mixed":
        return "Campuran"

    return "Positif" if "Positive" in r else "Negatif"
```

Kategori yang tidak dikenal akan otomatis masuk ke kelas Negatif. Hal ini dapat menyebabkan kesalahan pelabelan.

### Keputusan teknis

1. Mempertahankan penghapusan duplikasi berdasarkan `app_id`.
2. Mempertahankan konversi tanggal menggunakan `errors="coerce"`.
3. Mempertahankan aturan perbaikan harga.
4. Menambahkan validasi kategori rating.
5. Menambahkan pemeriksaan missing value pada seluruh fitur.

### Kode revisi

```python
import numpy as np
import pandas as pd

# Menghapus duplikasi berdasarkan ID game
df = df.drop_duplicates(
    subset="app_id",
    keep="first"
).copy()

# Konversi tanggal
df["date_release"] = pd.to_datetime(
    df["date_release"],
    errors="coerce"
)

# Menghapus data penting yang tidak tersedia
df = df.dropna(
    subset=[
        "date_release",
        "rating",
        "title"
    ]
).copy()

# Konversi fitur harga
for col in ["price_original", "price_final"]:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Memperbaiki data harga yang tidak konsisten
bad = (
    df["price_original"].notna()
    & df["price_final"].notna()
    & (df["price_final"] > df["price_original"])
)

df.loc[bad, "price_original"] = (
    df.loc[bad, "price_final"]
)

# Menghitung diskon
df["discount"] = np.where(
    df["price_original"] > 0,
    (
        1
        - df["price_final"]
        / df["price_original"].replace(0, np.nan)
    ) * 100,
    0
)

# Validasi kategori rating
def gabung(r):
    if pd.isna(r):
        return None

    if r == "Mixed":
        return "Campuran"

    if "Positive" in r:
        return "Positif"

    if "Negative" in r:
        return "Negatif"

    return None


df["label"] = df["rating"].apply(gabung)

# Menghapus label yang tidak dikenali
df = df.dropna(subset=["label"]).copy()

print("Distribusi kelas:")
print(df["label"].value_counts())

print("\nMissing value:")
print(df.isna().sum())
```

### Catatan teknis

Kode di atas belum mengimputasi seluruh missing value fitur.

Nilai kosong pada fitur numerik dan platform harus diperiksa maknanya sebelum diimputasi.

Contohnya, platform yang kosong belum tentu berarti game tidak mendukung platform tersebut.

Keputusan imputasi harus mengikuti definisi dataset, bukan sekadar mengubah semua nilai kosong menjadi nol.

---

## 3.3 Data Transformation

Notebook menggunakan 12 fitur:

```python
FEATURES = [
    "price_original",
    "price_final",
    "discount",
    "is_free",
    "year",
    "month",
    "win",
    "mac",
    "linux",
    "n_platform",
    "title_len",
    "title_words"
]
```

### Analisis

| Fitur | Penjelasan |
|---|---|
| price_original | Harga asli game |
| price_final | Harga setelah diskon |
| discount | Persentase diskon |
| is_free | Status game gratis |
| year | Tahun rilis |
| month | Bulan rilis |
| win | Dukungan Windows |
| mac | Dukungan macOS |
| linux | Dukungan Linux |
| n_platform | Jumlah platform |
| title_len | Panjang karakter judul |
| title_words | Jumlah kata judul |

Beberapa fitur memiliki kemungkinan korelasi kuat, seperti `price_original` dan `price_final`, atau `price_final` dan `is_free`.

Korelasi tidak otomatis mengharuskan fitur dihapus. Evaluasi pengurangan fitur sebaiknya dilakukan sebagai eksperimen terpisah.

### Keputusan teknis

Mempertahankan 12 fitur asli agar perbandingan dengan model sebelumnya tetap dapat dilakukan.

### Kode revisi

```python
FEATURES = [
    "price_original",
    "price_final",
    "discount",
    "is_free",
    "year",
    "month",
    "win",
    "mac",
    "linux",
    "n_platform",
    "title_len",
    "title_words"
]


def buat_fitur(d):
    X = d[
        [
            "price_original",
            "price_final",
            "discount"
        ]
    ].copy()

    X["is_free"] = (
        d["price_final"] == 0
    ).astype(int)

    X["year"] = d["date_release"].dt.year

    X["month"] = d["date_release"].dt.month

    for col in ["win", "mac", "linux"]:
        X[col] = pd.to_numeric(
            d[col],
            errors="coerce"
        )

    X["n_platform"] = X[
        ["win", "mac", "linux"]
    ].sum(axis=1, min_count=1)

    X["title_len"] = d["title"].str.len()

    X["title_words"] = (
        d["title"].str.split().str.len()
    )

    return X[FEATURES]


X = buat_fitur(df)
y = df["label"]

print("Ukuran fitur:", X.shape)
print("Missing value:")
print(X.isna().sum())
```

---

# 4. CODE REVIEW MODELING

## 4.1 Algoritma yang Digunakan

Notebook menggunakan lima model:

| Algoritma | Peran |
|---|---|
| Dummy Classifier | Baseline |
| Logistic Regression | Klasifikasi linear |
| Decision Tree | Pohon keputusan |
| Random Forest | Ensemble berbasis decision tree |
| HistGradientBoosting | Gradient boosting |

Pemilihan algoritma sudah baik karena mencakup pendekatan linear, tree-based, dan ensemble.

Dummy Classifier penting untuk mengetahui apakah model Machine Learning memberikan peningkatan dibandingkan strategi prediksi kelas mayoritas.

## 4.2 Pembagian Dataset

Implementasi awal:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=SEED
)
```

Implementasi sudah tepat karena data training dan testing dipisahkan, proporsi kelas dijaga dengan stratifikasi, dan random state meningkatkan reproduktibilitas.

**Keputusan teknis:** Mempertahankan pembagian 80:20.

Preprocessing yang mempelajari statistik data harus di-fit hanya pada data training, misalnya melalui pipeline, untuk menghindari data leakage.

## 4.3 Cross-Validation

Implementasi awal:

```python
cv = StratifiedKFold(
    3,
    shuffle=True,
    random_state=SEED
)
```

Tiga fold dapat digunakan, tetapi hasil evaluasi berpotensi sensitif terhadap pembagian data.

**Keputusan teknis:** Menggunakan lima fold apabila jumlah sampel pada kelas terkecil mencukupi.

```python
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)
```

## 4.4 Evaluasi Model

Metrik yang digunakan:

- **Accuracy:** proporsi prediksi yang benar.
- **Balanced Accuracy:** rata-rata recall setiap kelas.
- **Macro F1:** rata-rata F1-score setiap kelas dengan bobot sama.

Macro F1 dipertahankan sebagai metrik utama karena distribusi kelas rating berpotensi tidak seimbang.

### Kode revisi evaluasi CV

```python
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro"
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

hasil = {}

for name, model in models.items():

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    hasil[name] = {
        "accuracy": scores[
            "test_accuracy"
        ].mean(),

        "balanced_accuracy": scores[
            "test_balanced_accuracy"
        ].mean(),

        "f1_macro": scores[
            "test_f1_macro"
        ].mean()
    }

hasil_cv = (
    pd.DataFrame(hasil)
    .T
    .sort_values(
        "f1_macro",
        ascending=False
    )
)

display(hasil_cv)
```

---

# 5. HYPERPARAMETER TUNING

## 5.1 Temuan

Notebook menggunakan RandomizedSearchCV untuk melakukan tuning pada model dengan Macro F1 cross-validation tertinggi.

Pendekatan tersebut sesuai untuk mengurangi jumlah kombinasi parameter yang harus diuji.

Namun, pemilihan model dan tuning menggunakan data training yang sama berpotensi menyebabkan selection bias. Nilai `best_score_` bukan estimasi performa akhir yang sepenuhnya independen.

## 5.2 Keputusan teknis

Mempertahankan RandomizedSearchCV dan menambahkan:

- `n_jobs=-1`.
- `return_train_score=True`.
- Pelaporan parameter terbaik.
- Evaluasi akhir hanya menggunakan test set.

Nested cross-validation dapat dipertimbangkan untuk penelitian dengan tuntutan validasi lebih kuat.

## 5.3 Kode revisi

```python
from sklearn.model_selection import (
    RandomizedSearchCV
)

best_name = (
    hasil_cv
    .drop(index="Baseline (mayoritas)")
    .index[0]
)

grids = {
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1, 10]
    },

    "Decision Tree": {
        "model__max_depth": [6, 8, 10, 14],
        "model__min_samples_leaf": [10, 30, 100]
    },

    "Random Forest": {
        "model__max_depth": [10, 14, 18],
        "model__min_samples_leaf": [5, 10, 25],
        "model__max_features": ["sqrt", 0.5]
    },

    "HistGradientBoosting": {
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__min_samples_leaf": [20, 50, 100]
    }
}

n_iter = min(
    8,
    int(
        np.prod([
            len(v)
            for v in grids[best_name].values()
        ])
    )
)

search = RandomizedSearchCV(
    estimator=models[best_name],
    param_distributions=grids[best_name],
    n_iter=n_iter,
    scoring="f1_macro",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    return_train_score=True
)

search.fit(X_train, y_train)

best_model = search.best_estimator_

print("Model:", best_name)
print("Parameter terbaik:", search.best_params_)
print("Macro F1 CV:", search.best_score_)
```

**Catatan kompatibilitas:** Nama parameter `model__...` mengasumsikan estimator dibungkus dalam Pipeline dengan langkah bernama `model`. Jika nama langkah pada notebook berbeda, sesuaikan prefix parameter. Ruang parameter juga harus disesuaikan dengan definisi model aktual.

---

# 6. EVALUASI DAN INTERPRETASI

## 6.1 Classification Report

Classification report memberikan:

- Precision.
- Recall.
- F1-score.
- Support.

Ketiga kategori rating harus dianalisis secara terpisah. Accuracy tinggi belum tentu berarti model mampu mengklasifikasikan kelas Campuran dan Negatif dengan baik.

## 6.2 Confusion Matrix

Confusion matrix yang dinormalisasi berdasarkan kelas sebenarnya dapat digunakan untuk melihat distribusi kesalahan prediksi setiap kelas.

## 6.3 Permutation Importance

Implementasi awal menggunakan lima pengulangan:

```python
imp = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="f1_macro",
    n_repeats=5,
    random_state=SEED
)
```

Lima pengulangan dapat menghasilkan estimasi yang kurang stabil. Fitur berkorelasi juga dapat memengaruhi interpretasi importance.

### Keputusan teknis

Meningkatkan pengulangan menjadi 20 dan menampilkan rata-rata serta standar deviasi.

### Kode revisi

```python
from sklearn.inspection import (
    permutation_importance
)

imp = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="f1_macro",
    n_repeats=20,
    random_state=42,
    n_jobs=-1
)

importance = pd.DataFrame({
    "feature": FEATURES,
    "importance_mean": imp.importances_mean,
    "importance_std": imp.importances_std
})

importance = importance.sort_values(
    "importance_mean",
    ascending=True
)

display(importance)

importance.set_index(
    "feature"
)["importance_mean"].plot.barh(
    title="Permutation Feature Importance",
    figsize=(9, 6)
)

plt.xlabel("Mean decrease in Macro F1")
plt.tight_layout()
plt.show()
```

---

# 7. CODE REVIEW APLIKASI STREAMLIT

File: `app.py`

## 7.1 Pemuatan Model

Implementasi awal:

```python
@st.cache_resource
def muat_model():
    return joblib.load(
        Path(__file__).parent / "model_steam.joblib"
    )
```

### Temuan

Kelebihan:

- Menggunakan cache resource.
- Path model menggunakan lokasi relatif.
- Menghindari pemuatan model berulang.

Kekurangan:

- Hanya menangani FileNotFoundError.
- Belum memeriksa struktur paket model.
- Belum menangani kesalahan deserialisasi.
- Belum terdapat validasi versi library.

### Keputusan teknis

Mempertahankan cache resource dan menambahkan pemeriksaan isi paket.

**Catatan keamanan:** Joblib hanya boleh memuat model dari sumber tepercaya karena proses deserialisasi dapat menjalankan kode berbahaya.

## 7.2 Validasi Input

Implementasi awal:

```python
if not judul.strip() or not platform:
    st.warning(
        "Isi judul dan pilih minimal satu platform."
    )
    st.stop()
```

Validasi sudah memeriksa judul dan platform. Namun, belum terdapat validasi tambahan untuk input yang berada di luar distribusi data pelatihan.

### Keputusan teknis

Mempertahankan validasi dasar dan menambahkan penanganan input yang lebih aman.

## 7.3 Konsistensi Fitur

Aplikasi membuat 12 fitur yang sama dengan notebook.

Hal ini merupakan keputusan yang benar.

Namun, terdapat risiko perbedaan implementasi apabila fungsi feature engineering di notebook diubah tanpa memperbarui aplikasi.

### Keputusan teknis

Mempertahankan urutan fitur dari paket model:

```python
X = pd.DataFrame([baris])[paket["features"]]
```

Menambahkan validasi nama fitur sebelum prediksi.

---

# 8. SNIPPET FINAL APP.PY

Berikut versi aplikasi yang direkomendasikan setelah code review.

```python
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Prediksi Rating Game Steam",
    page_icon="🎮",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model_steam.joblib"


# ==========================================
# 2. PEMUATAN MODEL
# ==========================================

@st.cache_resource
def muat_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "File model_steam.joblib tidak ditemukan."
        )

    paket = joblib.load(MODEL_PATH)

    required_keys = {
        "model",
        "name",
        "features",
        "metrics"
    }

    if not isinstance(paket, dict):
        raise ValueError(
            "Format paket model tidak valid."
        )

    missing = required_keys - set(paket.keys())

    if missing:
        raise ValueError(
            f"Komponen paket model tidak lengkap: {missing}"
        )

    if not hasattr(paket["model"], "predict"):
        raise ValueError(
            "Objek model tidak memiliki metode predict."
        )

    if not hasattr(paket["model"], "predict_proba"):
        raise ValueError(
            "Model tidak mendukung predict_proba."
        )

    return paket


# ==========================================
# 3. TAMPILAN UTAMA
# ==========================================

st.title("🎮 Prediksi Rating Game Steam")

st.write(
    """
    Aplikasi ini memperkirakan kategori rating game
    berdasarkan harga, diskon, platform, tanggal rilis,
    dan karakteristik judul game.
    """
)


# ==========================================
# 4. MEMUAT PAKET MODEL
# ==========================================

try:

    paket = muat_model()

except FileNotFoundError as error:

    st.error(str(error))
    st.stop()

except Exception as error:

    st.error(
        f"Gagal memuat model: {error}"
    )

    st.stop()


# ==========================================
# 5. INPUT DATA GAME
# ==========================================

st.subheader("Informasi Game")

judul = st.text_input(
    "Judul game",
    placeholder="Contoh: Dungeon Quest"
)

rilis = st.date_input(
    "Tanggal rilis",
    value=date(2023, 1, 1),
    min_value=date(1997, 1, 1),
    max_value=date.today()
)

kiri, kanan = st.columns(2)

harga_asli = kiri.number_input(
    "Harga asli (USD)",
    min_value=0.0,
    max_value=300.0,
    value=9.99,
    step=1.0
)

diskon = kanan.slider(
    "Diskon (%)",
    min_value=0,
    max_value=90,
    value=0
)

platform = st.multiselect(
    "Platform",
    ["Windows", "macOS", "Linux"],
    default=["Windows"]
)


# ==========================================
# 6. PROSES PREDIKSI
# ==========================================

if st.button(
    "Prediksi Rating",
    type="primary"
):

    # Validasi judul
    judul = judul.strip()

    if not judul:

        st.warning(
            "Judul game tidak boleh kosong."
        )

        st.stop()

    # Validasi platform
    if not platform:

        st.warning(
            "Pilih minimal satu platform."
        )

        st.stop()

    # Perhitungan harga akhir
    harga_akhir = round(
        harga_asli * (1 - diskon / 100),
        2
    )

    # Encoding platform
    win = int("Windows" in platform)
    mac = int("macOS" in platform)
    linux = int("Linux" in platform)

    # ======================================
    # PEMBENTUKAN FITUR
    # ======================================

    baris = {

        "price_original": harga_asli,

        "price_final": harga_akhir,

        "discount": (
            float(diskon)
            if harga_asli > 0
            else 0.0
        ),

        "is_free": int(harga_akhir == 0),

        "year": rilis.year,

        "month": rilis.month,

        "win": win,

        "mac": mac,

        "linux": linux,

        "n_platform": win + mac + linux,

        "title_len": len(judul),

        "title_words": len(judul.split())
    }

    # ======================================
    # VALIDASI STRUKTUR FITUR
    # ======================================

    try:

        features = paket["features"]

        if not isinstance(features, list):
            raise ValueError(
                "Daftar fitur model tidak valid."
            )

        missing = set(features) - set(baris.keys())

        if missing:
            raise ValueError(
                f"Fitur tidak ditemukan: {missing}"
            )

        X = pd.DataFrame(
            [baris]
        )[features]

        if X.isna().any().any():
            raise ValueError(
                "Input mengandung nilai kosong."
            )

        # ==================================
        # PREDIKSI
        # ==================================

        model = paket["model"]

        hasil = model.predict(X)[0]

        skor_prediksi = model.predict_proba(X)[0]

        skor = pd.Series(
            skor_prediksi,
            index=model.classes_
        )

        # ==================================
        # TAMPILAN HASIL
        # ==================================

        st.divider()

        st.subheader("Hasil Prediksi")

        st.success(
            f"Perkiraan Rating: {hasil}"
        )

        st.write("Skor masing-masing kelas:")

        st.bar_chart(skor)

        st.caption(
            "Skor model bukan probabilitas yang "
            "terkalibrasi secara otomatis."
        )

        # ==================================
        # INFORMASI TAMBAHAN
        # ==================================

        if rilis.year > 2023:

            st.info(
                "Data pelatihan dibatasi sampai tahun "
                "2023. Prediksi untuk tahun setelahnya "
                "perlu diinterpretasikan dengan hati-hati."
            )

        st.write("Detail fitur yang digunakan:")

        st.dataframe(
            X,
            use_container_width=True
        )

    except Exception as error:

        st.error(
            f"Terjadi kesalahan saat prediksi: {error}"
        )


# ==========================================
# 7. INFORMASI PERFORMA MODEL
# ==========================================

st.divider()

st.subheader("Informasi Model")

metrics = paket["metrics"]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Accuracy",
    f"{metrics['accuracy']:.1%}"
)

col2.metric(
    "Balanced Accuracy",
    f"{metrics['balanced_accuracy']:.1%}"
)

col3.metric(
    "Macro F1",
    f"{metrics['f1_macro']:.3f}"
)

st.caption(
    f"Model yang digunakan: {paket['name']}. "
    "Performa berasal dari evaluasi data uji."
)

st.caption(
    "Hasil prediksi merupakan estimasi berdasarkan "
    "pola data pelatihan, bukan penentu kualitas game."
)
```

### Catatan kompatibilitas

Kode aplikasi mempertahankan struktur paket model notebook saat ini.

Angka tahun 2023 masih mengikuti batas dataset yang dinyatakan dalam notebook. Jika dataset pelatihan diperbarui, metadata tahun pelatihan sebaiknya ikut disimpan dalam paket model.

---

# 9. SNIPPET FINAL PENYIMPANAN MODEL

Implementasi awal:

```python
joblib.dump(
    {
        "model": best_model,
        "name": best_name,
        "features": FEATURES,
        "metrics": metrics
    },
    "model_steam.joblib",
    compress=3
)
```

### Rekomendasi

Tambahkan metadata agar model lebih mudah dilacak.

```python
from datetime import datetime, timezone
import joblib

paket_model = {

    "model": best_model,

    "name": best_name,

    "features": FEATURES,

    "metrics": metrics,

    "metadata": {

        "project": "Steam Game Rating Classification",

        "method": "KDD",

        "task": "Multiclass Classification",

        "classes": list(best_model.classes_),

        "training_data_cutoff": 2023,

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "random_state": SEED

    }
}

joblib.dump(
    paket_model,
    "model_steam.joblib",
    compress=3
)

print("Model berhasil disimpan.")
```

Penambahan metadata tidak mengubah proses prediksi, tetapi meningkatkan keterlacakan artefak model.

---

# 10. DAFTAR BUG DAN TEMUAN CODE REVIEW

| ID | Temuan | Kategori | Prioritas |
|---|---|---|---|
| BUG-01 | Dataset pertama dipilih tanpa pemeriksaan duplikasi nama file | Data Selection | Sedang |
| BUG-02 | Kolom wajib belum divalidasi | Data Selection | Tinggi |
| BUG-03 | Missing value fitur numerik belum ditangani secara eksplisit | Preprocessing | Tinggi |
| BUG-04 | Kategori rating tidak dikenal otomatis dianggap Negatif | Preprocessing | Tinggi |
| BUG-05 | Duplikasi app_id belum diperiksa konsistensinya | Preprocessing | Sedang |
| BUG-06 | Validasi distribusi dan korelasi fitur masih terbatas | Feature Engineering | Sedang |
| BUG-07 | Cross-validation hanya menggunakan tiga fold | Modeling | Sedang |
| BUG-08 | Seleksi model dan tuning menggunakan CV yang sama | Evaluasi | Tinggi |
| BUG-09 | Permutation importance hanya menggunakan lima pengulangan | Interpretasi | Sedang |
| BUG-10 | Pemuatan model hanya menangani FileNotFoundError | Deployment | Sedang |
| BUG-11 | Struktur paket model belum divalidasi | Deployment | Sedang |
| BUG-12 | Validasi input aplikasi masih terbatas | Deployment | Sedang |
| BUG-13 | Batas tahun training ditulis secara manual | Deployment | Rendah |
| BUG-14 | Versi model dan library belum tercatat dalam metadata model | Maintenance | Sedang |

**Penting:** BUG-03 tidak berarti sudah terbukti terjadi kegagalan training. Artinya, kode belum menjamin bahwa seluruh fitur bebas dari missing value. Dampaknya perlu dikonfirmasi menggunakan dataset aktual.

---

# 11. KEPUTUSAN TEKNIS

| No. | Komponen | Keputusan |
|---|---|---|
| 1 | Metode | Tetap menggunakan KDD |
| 2 | Target | Tiga kelas rating |
| 3 | Dataset | Tetap menggunakan games.csv |
| 4 | Pembagian data | 80% training, 20% testing |
| 5 | Stratifikasi | Dipertahankan |
| 6 | Jumlah fitur | Mempertahankan 12 fitur |
| 7 | Baseline | Mempertahankan DummyClassifier |
| 8 | Algoritma | Mempertahankan lima model |
| 9 | Metrik utama | Macro F1 |
| 10 | Metrik tambahan | Accuracy dan Balanced Accuracy |
| 11 | Cross-validation | Direkomendasikan lima fold |
| 12 | Tuning | Mempertahankan RandomizedSearchCV |
| 13 | Interpretasi | Mempertahankan permutation importance |
| 14 | Penyimpanan | Tetap menggunakan Joblib |
| 15 | Deployment | Tetap menggunakan Streamlit |

## 11.1 Alasan Pemilihan Macro F1

Dataset memiliki tiga kelas rating dengan kemungkinan jumlah sampel yang tidak seimbang.

Jika hanya menggunakan Accuracy, model berpotensi terlihat memiliki performa tinggi karena lebih sering memprediksi kelas mayoritas.

Macro F1 memberikan bobot yang sama terhadap setiap kelas.

Dengan demikian, kemampuan model dalam memprediksi kelas Negatif, Campuran, dan Positif dapat dievaluasi secara lebih seimbang.

## 11.2 Alasan Mempertahankan 12 Fitur

Seluruh fitur memiliki keterkaitan dengan karakteristik game.

Pengurangan fitur sebaiknya dilakukan melalui eksperimen terpisah.

Hasil eksperimen dapat dibandingkan menggunakan Macro F1, Balanced Accuracy, dan stabilitas performa.

## 11.3 Alasan Mempertahankan Streamlit

Streamlit sesuai untuk implementasi aplikasi Machine Learning sederhana karena:

- Tidak membutuhkan frontend terpisah.
- Mendukung input numerik dan teks.
- Memiliki komponen visualisasi.
- Mudah diintegrasikan dengan Scikit-learn.
- Mendukung penggunaan model Joblib.

---

# 12. STRUKTUR DIREKTORI YANG DIREKOMENDASIKAN

```text
steam-rating-classification/
│
├── data/
│   └── games.csv
│
├── notebooks/
│   └── klasifikasi_rating_steam_kdd.ipynb
│
├── models/
│   └── model_steam.joblib
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

Jika model ditempatkan di direktori `models/`, sesuaikan `MODEL_PATH` pada aplikasi:

```python
MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "model_steam.joblib"
)
```

File dataset besar dan artefak model sebaiknya tidak dimasukkan ke repository publik tanpa mempertimbangkan ukuran dan ketentuan distribusinya.

---

# 13. TESTING DAN VALIDASI

## 13.1 Testing Dataset

- [ ] Dataset dapat dibaca.
- [ ] Seluruh kolom wajib tersedia.
- [ ] Tidak ada app_id duplikat yang tidak ditangani.
- [ ] Format tanggal valid.
- [ ] Kategori rating dikenali.
- [ ] Missing value telah diperiksa.
- [ ] Nilai harga tidak negatif.
- [ ] Distribusi kelas tercatat.

## 13.2 Testing Model

- [ ] Seluruh model berhasil dilatih.
- [ ] Cross-validation berhasil.
- [ ] Macro F1 dapat dihitung.
- [ ] Hyperparameter tuning berhasil.
- [ ] Classification report berhasil dibuat.
- [ ] Confusion matrix berhasil dibuat.
- [ ] Permutation importance berhasil dibuat.
- [ ] Model dapat disimpan.

## 13.3 Testing Aplikasi

- [ ] Aplikasi dapat dijalankan.
- [ ] Model berhasil dimuat.
- [ ] Judul kosong ditolak.
- [ ] Platform kosong ditolak.
- [ ] Input harga diproses dengan benar.
- [ ] Diskon dihitung dengan benar.
- [ ] Seluruh fitur sesuai dengan model.
- [ ] Hasil prediksi muncul.
- [ ] Skor setiap kelas ditampilkan.
- [ ] Informasi performa model muncul.

## 13.4 Perintah Menjalankan Aplikasi

```bash
pip install -r requirements.txt

streamlit run app.py
```

---

# 14. KETERBATASAN PENELITIAN

## 14.1 Keterbatasan Fitur

Model hanya menggunakan 12 fitur yang berkaitan dengan harga, platform, tanggal rilis, dan judul.

Belum menggunakan:

- Genre game.
- Deskripsi game.
- Developer.
- Publisher.
- Jumlah pemain.
- Informasi gameplay.
- Informasi kualitas teknis game.

## 14.2 Keterbatasan Prediksi

Rating game tidak hanya dipengaruhi oleh harga dan karakteristik produk.

Karena itu, model tidak dapat dianggap sebagai penilai kualitas game secara menyeluruh.

## 14.3 Keterbatasan Generalisasi

Data pelatihan yang digunakan dalam notebook dibatasi sampai tahun 2023.

Perubahan tren game, kebijakan Steam, dan karakteristik pasar dapat menyebabkan distribusi data baru berbeda dari data pelatihan.

## 14.4 Keterbatasan Evaluasi

Pemilihan model dan tuning berdasarkan cross-validation yang sama dapat menyebabkan estimasi performa validasi terlalu optimistis.

Nested cross-validation dapat dipertimbangkan untuk penelitian lanjutan.

Evaluasi akhir harus tetap menggunakan data uji yang tidak digunakan selama proses pemilihan model.

---

# 15. KESIMPULAN AKHIR CODE REVIEW

Berdasarkan pemeriksaan terhadap notebook dan aplikasi Streamlit, proyek klasifikasi rating game Steam telah memiliki struktur pengembangan Machine Learning yang cukup baik.

Implementasi tahapan KDD sudah terlihat jelas mulai dari pengumpulan data, preprocessing, transformasi fitur, pemodelan, evaluasi, hingga deployment.

Penggunaan beberapa algoritma klasifikasi merupakan kelebihan karena memungkinkan perbandingan pendekatan yang berbeda.

Pemilihan Macro F1 juga tepat untuk mengevaluasi performa klasifikasi dengan distribusi kelas yang tidak seimbang.

Dari sisi deployment, penggunaan Streamlit dan Joblib sudah sesuai dengan kebutuhan aplikasi prediksi sederhana.

Namun, kualitas proyek masih dapat ditingkatkan melalui perbaikan validasi dataset, penanganan missing value, validasi kategori rating, peningkatan metodologi cross-validation, dan penguatan validasi input aplikasi.

Perbaikan tersebut penting agar sistem tidak hanya dapat berjalan, tetapi juga menghasilkan prediksi yang lebih konsisten, dapat direproduksi, dan dapat dipertanggungjawabkan secara akademis.

## Status Akhir Review

- Struktur arsitektur: Layak dipertahankan.
- Metode KDD: Layak dipertahankan.
- Feature engineering: Layak dipertahankan dengan validasi tambahan.
- Modeling: Layak dipertahankan dengan peningkatan evaluasi.
- Deployment: Layak dipertahankan dengan penguatan validasi.
- Kesiapan penelitian: Memerlukan revisi dan pengujian ulang.

**Catatan final:** Belum ada klaim peningkatan akurasi, Macro F1, atau performa model setelah revisi karena snippet yang direkomendasikan belum dieksekusi terhadap dataset asli. Semua perubahan harus diuji sebelum hasilnya dicantumkan sebagai hasil eksperimen penelitian.
