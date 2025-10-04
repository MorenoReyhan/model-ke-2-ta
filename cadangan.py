import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_percentage_error

# --- [FUNGSI UTAMA] ---

# Fungsi untuk memuat model dan scaler, di-cache agar lebih cepat
@st.cache_resource
def load_model_and_scaler():
    """Memuat model Keras dan scaler joblib."""
    # Memuat model
    model = tf.keras.models.load_model("model_wti.keras", compile=False, safe_mode=False)
    # Memuat scaler
    scaler_y = joblib.load("scaler_y_case_1.pkl")
    return model, scaler_y

# Fungsi untuk memuat dan membersihkan data, di-cache agar lebih cepat
@st.cache_data
def load_data(filepath):
    """Memuat data dari CSV, membersihkan kolom tanggal."""
    data = pd.read_csv(filepath)
    # Ubah ke datetime, paksa nilai error menjadi NaT (Not a Time)
    data['Date'] = pd.to_datetime(data['Date'], dayfirst=True, errors='coerce')
    # Hapus semua baris di mana kolom 'Date' memiliki nilai NaT
    data.dropna(subset=['Date'], inplace=True)
    return data

def forecast_future(model, initial_sequence, horizon):
    """
    Melakukan prediksi iteratif untuk beberapa hari ke depan (forecast).
    """
    current_sequence = list(initial_sequence.flatten())
    future_predictions_scaled = []

    for _ in range(horizon):
        input_for_pred = np.array(current_sequence).reshape(1, len(current_sequence), 1)
        
        # --- [SOLUSI KONSISTENSI] ---
        # Logika ini sekarang sama persis dengan logika prediksi pada data uji
        # 1. Dapatkan urutan prediksi mentah dari model
        pred_sequence = model.predict(input_for_pred, verbose=0)
        
        # 2. Ambil hanya nilai terakhir dari urutan tersebut
        next_value_scaled = pred_sequence[0][-1][0]

        future_predictions_scaled.append(next_value_scaled)
        
        # Perbarui sekuens: hapus nilai pertama, tambahkan prediksi baru di akhir
        current_sequence.pop(0)
        current_sequence.append(next_value_scaled)
        
    return np.array(future_predictions_scaled)

def create_test_sequences(scaled_data, time_steps, test_period):
    """Membuat sekuens data untuk pengujian model."""
    test_data_scaled = scaled_data[-(test_period + time_steps):]
    X_test_seq, y_test_seq = [], []
    for i in range(len(test_data_scaled) - time_steps):
        X_test_seq.append(test_data_scaled[i:(i + time_steps), 0])
        y_test_seq.append(test_data_scaled[i + time_steps, 0])
    
    X_test = np.array(X_test_seq)
    y_test = np.array(y_test_seq).reshape(-1, 1)
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
    
    return X_test, y_test

# --- [UI STREAMLIT] ---

st.set_page_config(layout="wide")
st.title("📈 Dasbor Prediksi & Forecast Harga Minyak Mentah WTI")
st.write("Dasbor ini memvisualisasikan performa model pada data uji dan melakukan forecast untuk hari-hari berikutnya.")

# Memuat model dan data dengan penanganan error
try:
    model, scaler_y = load_model_and_scaler()
    data = load_data("Data PA Fix_revisi.csv")
except Exception as e:
    st.error(f"Error: Gagal memuat file model, scaler, atau data. Pastikan file ada dan tidak rusak.")
    st.error(f"Detail error: {e}")
    st.info("Pastikan file `model_wti.keras`, `scaler_y_case_1.pkl`, dan `Data PA Fix_revisi.csv` sudah ada di repository GitHub Anda.")
    st.stop()

# --- [MENU UTAMA: FORECAST MENU] ---

def forecast_menu():
    st.header("Forecast Menu")
    
    # --- [BARU] Persiapan Data & Kalkulasi Split 80/10/10 ---
    total_data = len(data)
    train_size = int(total_data * 0.8)
    val_size = int(total_data * 0.1)
    # 'test_period' sekarang dihitung secara dinamis berdasarkan 10% sisa data
    test_period = total_data - train_size - val_size
    
    st.info(f"Total data: {total_data} baris. Menggunakan **{test_period} hari terakhir** sebagai Data Uji (sesuai rasio 80/10/10).")
    
    # --- Konfigurasi ---
    time_steps = 30

    # --- Persiapan Data ---
    y_raw = data["WTI"].values.reshape(-1, 1)
    y_scaled = scaler_y.transform(y_raw)
    
    if len(y_scaled) <= test_period + time_steps:
        st.warning("Data tidak cukup untuk melakukan pengujian dan forecast.")
        return

    # --- [DIPERBARUI] Input Pengguna ---
    horizon = st.slider("Pilih horizon forecast (hari ke depan):", min_value=1, max_value=30, value=7, step=1)

    if st.button("🚀 Buat Visualisasi & Forecast", type="primary"):
        with st.spinner("Memproses prediksi... Mohon tunggu sebentar."):
            # 1. Membuat prediksi pada data uji (test set)
            X_test, y_test_scaled = create_test_sequences(y_scaled, time_steps, test_period)
            
            # --- [SOLUSI DEFINITIF] ---
            # Lakukan prediksi satu per satu dan ambil hanya nilai prediksi terakhir dari setiap sekuens
            predictions_list = []
            for i in range(len(X_test)):
                input_seq = X_test[i].reshape(1, time_steps, 1)
                # Model mengembalikan sekuens prediksi, misal: shape (1, 30, 1)
                pred_sequence = model.predict(input_seq, verbose=0)
                # Kita hanya ambil nilai terakhir dari sekuens tersebut
                last_pred_value = pred_sequence[0][-1][0]
                predictions_list.append(last_pred_value)
            
            # Sekarang 'predictions_list' adalah list angka biasa, aman untuk diubah ke array
            test_pred_scaled = np.array(predictions_list).reshape(-1, 1)
            
            # Melakukan inverse transform
            y_test_unscaled = scaler_y.inverse_transform(y_test_scaled)
            test_pred_unscaled = scaler_y.inverse_transform(test_pred_scaled)


            # 2. Melakukan forecast untuk masa depan
            last_sequence_scaled = y_scaled[-time_steps:]
            future_pred_scaled = forecast_future(model, last_sequence_scaled, horizon)
            future_pred_unscaled = scaler_y.inverse_transform(future_pred_scaled.reshape(-1, 1))

            # 3. Menyiapkan tanggal untuk plotting
            last_actual_date = data['Date'].iloc[-1]
            test_dates = data['Date'].iloc[-test_period:]
            future_dates = pd.date_range(start=last_actual_date + pd.Timedelta(days=1), periods=horizon)
            
            # --- Visualisasi Grafik Gabungan ---
            st.subheader("Grafik Perbandingan: Aktual vs Prediksi vs Forecast")
            fig, ax = plt.subplots(figsize=(15, 7))
            
            # Plot data aktual pada periode uji
            ax.plot(test_dates, y_test_unscaled, label="Harga Aktual (Data Uji)", color="blue", marker='.')
            # Plot hasil prediksi pada periode uji
            ax.plot(test_dates, test_pred_unscaled, label="Prediksi pada Data Uji", color="red", linestyle='--')
            # Plot hasil forecast masa depan
            ax.plot(future_dates, future_pred_unscaled, label="Forecast Masa Depan", color="green", linestyle='--', marker='.')
            
            ax.set_title("Performa Model dan Forecast Harga WTI", fontsize=16)
            ax.set_xlabel("Tanggal")
            ax.set_ylabel("Harga (USD)")
            ax.legend()
            ax.grid(True, which='both', linestyle='--', linewidth=0.5)
            plt.tight_layout()
            st.pyplot(fig)

            # --- Tampilkan Metrik & Detail Forecast ---
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📊 Performa pada Data Uji")
                mape = mean_absolute_percentage_error(y_test_unscaled, test_pred_unscaled) * 100
                st.metric("MAPE (Mean Absolute Percentage Error)", f"{mape:.2f} %")

            with col2:
                st.subheader("📋 Detail Hasil Forecast")
                forecast_df = pd.DataFrame({
                    'Tanggal': future_dates,
                    'Prediksi Harga (USD)': future_pred_unscaled.flatten()
                })
                forecast_df['Tanggal'] = forecast_df['Tanggal'].dt.strftime('%d %B %Y')
                forecast_df['Prediksi Harga (USD)'] = forecast_df['Prediksi Harga (USD)'].map('${:,.2f}'.format)
                st.dataframe(forecast_df, use_container_width=True, height=250)
            
            st.success("✅ Proses selesai!")

# Menjalankan menu utama
forecast_menu()

