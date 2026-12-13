import joblib
import pandas as pd
import streamlit as st

# Konfigurasi halaman (harus menjadi perintah Streamlit pertama)
st.set_page_config(
    page_title="Prediksi Nilai Ujian",
    page_icon="📚",
    layout="centered",
)

# ---------- Konstanta ----------
MODEL_PATH = "model_pipeline.pkl"

NUMERIK = [
    "Study_Hours_Per_Day",
    "AI_Tools_Usage_Hours",
    "Sleep_Hours_Per_Night",
    "Previous_GPA",
    "Attendance_Percentage",
]
KATEGORIK = ["AI_Usage_Purpose"]
FITUR = NUMERIK + KATEGORIK

OPSI_KATEGORI = [
    "Concept Understanding",
    "Summarization",
    "Not Used",
    "Direct Assignment Solving",
]

# Rentang min-max dari data bersih (4.224 baris)
RENTANG = {
    "Study_Hours_Per_Day": (0.00, 11.57),
    "AI_Tools_Usage_Hours": (0.00, 6.38),
    "Sleep_Hours_Per_Night": (4.00, 10.38),
    "Previous_GPA": (2.00, 4.00),
    "Attendance_Percentage": (40.00, 100.00),
}

# Nilai awal input (rata-rata data latih, dibulatkan)
NILAI_AWAL = {
    "Study_Hours_Per_Day": 4.64,
    "AI_Tools_Usage_Hours": 1.51,
    "Sleep_Hours_Per_Night": 7.10,
    "Previous_GPA": 3.02,
    "Attendance_Percentage": 81.54,
}

RATA_RATA_NILAI_UJIAN = 69.34

METRIK = {"MAE": 4.112, "RMSE": 5.1175, "R2": 0.813}


# ---------- Fungsi ----------
@st.cache_resource
def muat_model(path):
    """Memuat model sekali saja dan menyimpannya di cache."""
    return joblib.load(path)


def validasi_input(nilai):
    """Mengembalikan daftar error (memblokir prediksi) dan peringatan."""
    errors, warnings = [], []

    if nilai["Study_Hours_Per_Day"] + nilai["Sleep_Hours_Per_Night"] > 24:
        errors.append(
            "Jam belajar dan jam tidur per hari melebihi 24 jam. "
            "Periksa kembali input Anda."
        )

    if nilai["AI_Usage_Purpose"] == "Not Used" and nilai["AI_Tools_Usage_Hours"] > 0:
        warnings.append(
            "Tujuan penggunaan AI 'Not Used', tetapi jam penggunaan AI lebih dari 0. "
            "Periksa kembali isian Anda."
        )

    for fitur, (bawah, atas) in RENTANG.items():
        if not bawah <= nilai[fitur] <= atas:
            warnings.append(
                f"{fitur} ({nilai[fitur]}) berada di luar rentang data latih "
                f"({bawah} sampai {atas}). Prediksi kurang reliable."
            )

    return errors, warnings


# ---------- Memuat model ----------
try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# ---------- Tampilan utama ----------
st.title("📚 Prediksi Nilai Ujian Akhir")
st.write(
    "Masukkan data kebiasaan belajar dan penggunaan AI mahasiswa "
    "untuk memperoleh prediksi nilai ujian akhir."
)

# ---------- Input pengguna ----------
st.subheader("Data Mahasiswa")

col1, col2 = st.columns(2)
with col1:
    study = st.number_input(
        "Jam belajar per hari",
        min_value=0.0,
        max_value=24.0,
        value=NILAI_AWAL["Study_Hours_Per_Day"],
        step=0.1,
    )
    ai_jam = st.number_input(
        "Jam penggunaan AI per hari",
        min_value=RENTANG["AI_Tools_Usage_Hours"][0],
        max_value=RENTANG["AI_Tools_Usage_Hours"][1],
        value=NILAI_AWAL["AI_Tools_Usage_Hours"],
        step=0.1,
    )
    tidur = st.number_input(
        "Jam tidur per malam",
        min_value=RENTANG["Sleep_Hours_Per_Night"][0],
        max_value=RENTANG["Sleep_Hours_Per_Night"][1],
        value=NILAI_AWAL["Sleep_Hours_Per_Night"],
        step=0.1,
    )

with col2:
    ipk_lalu = st.number_input(
        "IP semester sebelumnya (Previous GPA)",
        min_value=RENTANG["Previous_GPA"][0],
        max_value=RENTANG["Previous_GPA"][1],
        value=NILAI_AWAL["Previous_GPA"],
        step=0.01,
    )
    kehadiran = st.number_input(
        "Persentase kehadiran (%)",
        min_value=RENTANG["Attendance_Percentage"][0],
        max_value=RENTANG["Attendance_Percentage"][1],
        value=NILAI_AWAL["Attendance_Percentage"],
        step=0.1,
    )
    tujuan_ai = st.selectbox("Tujuan penggunaan AI", OPSI_KATEGORI)

# ---------- Tombol prediksi ----------
if st.button("Prediksi Nilai Ujian"):
    nilai = {
        "Study_Hours_Per_Day": study,
        "AI_Tools_Usage_Hours": ai_jam,
        "Sleep_Hours_Per_Night": tidur,
        "Previous_GPA": ipk_lalu,
        "Attendance_Percentage": kehadiran,
        "AI_Usage_Purpose": tujuan_ai,
    }

    errors, warnings = validasi_input(nilai)

    for pesan in errors:
        st.error(pesan)

    if not errors:
        for pesan in warnings:
            st.warning(pesan)

        try:
            data = pd.DataFrame([nilai], columns=FITUR)
            prediksi = float(model.predict(data)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            # Hasil dibatasi pada rentang nilai 0 sampai 100
            prediksi = min(max(prediksi, 0.0), 100.0)

            st.subheader("Hasil Prediksi")
            st.metric("Prediksi Nilai Ujian Akhir", f"{prediksi:.2f}")

            if prediksi >= RATA_RATA_NILAI_UJIAN:
                st.success("Prediksi berada di atas rata-rata nilai data latih.")
            else:
                st.info("Prediksi berada di bawah rata-rata nilai data latih.")

            # Visualisasi: prediksi dibandingkan rata-rata data latih
            grafik = pd.DataFrame(
                {"Nilai": [prediksi, RATA_RATA_NILAI_UJIAN]},
                index=["Prediksi Anda", "Rata-rata data latih"],
            )
            st.bar_chart(grafik)

# ---------- Informasi model ----------
with st.expander("Tentang model"):
    st.markdown(
        """
- **Algoritma**: Regresi Linear Berganda dengan StandardScaler dan OneHotEncoder dalam satu pipeline
- **Target**: Final_Exam_Score (skala 0 sampai 100)
- **Dataset**: 4.224 baris setelah pembersihan dari 4.329 baris awal
- **Atribut**: jam belajar, jam penggunaan AI, jam tidur, IP sebelumnya, kehadiran, dan tujuan penggunaan AI
        """
    )
    st.markdown("**Metrik evaluasi pada data uji (20%)**")
    st.table(pd.DataFrame(
        {"Metrik": list(METRIK.keys()), "Nilai": list(METRIK.values())}
    ))

st.caption(
    "Hasil merupakan estimasi model berdasarkan pola pada data latih, "
    "bukan jaminan nilai ujian mahasiswa."
)