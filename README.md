# Prediksi Nilai Ujian Akhir

Aplikasi Streamlit untuk memprediksi nilai ujian akhir mahasiswa menggunakan regresi linear berganda.

## Cara menjalankan

pip install -r requirements.txt
streamlit run ipk_app.py

## Model

- Algoritma: Regresi Linear Berganda dengan StandardScaler dan OneHotEncoder
- Target: Final_Exam_Score
- Dataset: 4.224 baris setelah pembersihan
- Metrik (data uji 20%): MAE 4.112, RMSE 5.1175, R2 0.813
- Versi scikit-learn: 1.10.0 (ganti dengan versi Anda)