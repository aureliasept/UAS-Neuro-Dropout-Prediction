from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf
import joblib
import os

app = Flask(__name__)

# --- CONFIG & LOAD MODEL ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'model_dropout.h5')
scaler_path = os.path.join(BASE_DIR, 'scaler.pkl')
encoder_path = os.path.join(BASE_DIR, 'label_encoder.pkl')

print("Loading assets...")
try:
    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    label_encoder = joblib.load(encoder_path)
    print("✅ Model & Scaler berhasil dimuat!")
except Exception as e:
    print(f"❌ Error loading files: {e}")
    print("Pastikan file .h5 dan .pkl ada di folder yang sama dengan app.py")

@app.route('/', methods=['GET', 'POST'])
def index():
    # Inisialisasi variabel agar tidak error jika GET request
    prediksi_text = ""
    probabilitas = ""
    warna_alert = ""

    if request.method == 'POST':
        try:
            # Ambil data dari form HTML
            nilai1 = float(request.form['nilai1'])
            nilai2 = float(request.form['nilai2'])
            umur = float(request.form['umur'])
            gender = int(request.form['gender'])
            beasiswa = int(request.form['beasiswa'])
            hutang = int(request.form['hutang'])
            ukt = int(request.form['ukt'])

            # Siapkan array input (34 fitur)
            input_data = np.zeros((1, 34))
            
            # Mapping data input ke posisi array yang benar
            input_data[0, 13] = hutang       # Debtor
            input_data[0, 14] = ukt          # Tuition fees
            input_data[0, 15] = gender       # Gender
            input_data[0, 16] = beasiswa     # Scholarship
            input_data[0, 17] = umur         # Age
            input_data[0, 23] = nilai1       # Grade Sem 1
            input_data[0, 29] = nilai2       # Grade Sem 2

            # Prediksi
            input_data_scaled = scaler.transform(input_data)
            hasil_prediksi = model.predict(input_data_scaled)
            kelas_index = np.argmax(hasil_prediksi)
            score = np.max(hasil_prediksi) * 100
            
            # Decode label
            label = label_encoder.inverse_transform([kelas_index])[0]

            # Tentukan output teks dan warna
            if label == 'Dropout':
                prediksi_text = "BERISIKO DROPOUT"
                warna_alert = "danger"
            elif label == 'Enrolled':
                prediksi_text = "MASIH AKTIF (ENROLLED)"
                warna_alert = "warning"
            else:
                prediksi_text = "LULUS (GRADUATE)"
                warna_alert = "success"
            
            probabilitas = f"{score:.2f}%"

        except Exception as e:
            prediksi_text = f"Error: {str(e)}"
            warna_alert = "danger"

    return render_template('index.html', prediksi=prediksi_text, prob=probabilitas, warna=warna_alert)

if __name__ == '__main__':
    app.run(debug=True)