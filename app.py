from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Rating Game Steam")


@st.cache_resource
def muat_model():
    return joblib.load(Path(__file__).parent / "model_steam.joblib")


st.title("Prediksi rating game Steam")
st.write("Isi data game untuk melihat perkiraan kelas ratingnya.")

try:
    paket = muat_model()
    kurang = {"model", "name", "features", "metrics"} - set(paket)
    if kurang:
        raise ValueError(f"isi paket model kurang: {kurang}")
except FileNotFoundError:
    st.error("model_steam.joblib tidak ditemukan. Unduh dari output Kaggle dan taruh sefolder dengan app.py.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}. Pastikan versi library sesuai requirements.txt.")
    st.stop()

judul = st.text_input("Judul game", placeholder="Contoh: Dungeon Quest")
rilis = st.date_input("Tanggal rilis", date(2023, 1, 1), min_value=date(1997, 1, 1), max_value=date(2030, 12, 31))
kiri, kanan = st.columns(2)
harga_asli = kiri.number_input("Harga asli (USD)", 0.0, 300.0, 9.99, step=1.0)
diskon = kanan.slider("Diskon (%)", 0, 90, 0)
platform = st.multiselect("Platform", ["Windows", "macOS", "Linux"], default=["Windows"])

if st.button("Prediksi rating", type="primary"):
    judul = judul.strip()
    if not judul or not platform:
        st.warning("Isi judul dan pilih minimal satu platform.")
        st.stop()
    harga_akhir = round(harga_asli * (1 - diskon / 100), 2)
    win, mac, linux = (int(p in platform) for p in ["Windows", "macOS", "Linux"])
    # Harus sama dengan fungsi buat_fitur di notebook
    baris = {
        "price_original": harga_asli,
        "price_final": harga_akhir,
        "discount": (1 - harga_akhir / harga_asli) * 100 if harga_asli > 0 else 0.0,
        "is_free": int(harga_akhir == 0),
        "year": rilis.year,
        "month": rilis.month,
        "win": win,
        "mac": mac,
        "linux": linux,
        "n_platform": win + mac + linux,
        "title_len": len(judul),
        "title_words": len(judul.split()),
    }
    X = pd.DataFrame([baris])[paket["features"]]
    model = paket["model"]
    st.subheader(f"Perkiraan: {model.predict(X)[0]}")
    skor = pd.Series(model.predict_proba(X)[0], index=model.classes_)
    st.bar_chart(skor)
    st.caption("Skor model, bukan peluang yang terkalibrasi.")
    tahun_maks = paket.get("tahun_maks", 2023)
    if rilis.year > tahun_maks:
        st.info(f"Data latih hanya sampai {tahun_maks}, jadi prediksi untuk tahun setelahnya kurang andal.")

m = paket["metrics"]
st.divider()
st.caption(
    f"Model: {paket['name']}. Data uji: akurasi {m['accuracy']:.1%}, "
    f"balanced accuracy {m['balanced_accuracy']:.1%}, macro F1 {m['f1_macro']:.3f}. "
    "Gunakan sebagai indikasi saja."
)
