from flask import Flask, jsonify, request
import numpy as np
from sklearn.linear_model import LinearRegression

app = Flask(__name__)


@app.route('/prediksi', methods=['POST'])
def prediksi():
    data = request.json
    
    # Cek apakah request.json None
    if request.json is None:
        return jsonify({"error": "Tidak ada JSON yang dikirim."}), 400

    # Cek apakah key 'tahun' ada di dalam request.json
    data = request.json
    if 'year_prediction' not in data:
        return jsonify({"error": "year_prediction is required"}), 400
    data = request.json
    if 'data_set' not in data:
        return jsonify({"error": "data_set is required"}), 400
    
    # olah Data
    tahun_prediksi = np.array(data['year_prediction']).reshape(-1, 1)
    data_set = data['data_set']
    tahun = np.array(data_set['year']).reshape(-1, 1)
    x1_laki_laki = np.array(data_set['maleData'])
    x2_perempuan = np.array(data_set['femaleData'])

    # Membuat model regresi linear untuk laki-laki
    model_laki_laki = LinearRegression()
    model_laki_laki.fit(tahun, x1_laki_laki)

    # Membuat model regresi linear untuk perempuan
    model_perempuan = LinearRegression()
    model_perempuan.fit(tahun, x2_perempuan)

    # API endpoint untuk melakukan prediksi
    
    # Melakukan prediksi
    prediksi_laki_laki = model_laki_laki.predict(tahun_prediksi)
    prediksi_perempuan = model_perempuan.predict(tahun_prediksi)
    
    # Menyiapkan hasil dalam bentuk JSON
    hasil = []
    for i, t in enumerate(tahun_prediksi.flatten()):
        hasil.append({
            "tahun": int(t),
            "prediksi_laki_laki": int(prediksi_laki_laki[i]),
            "prediksi_perempuan": int(prediksi_perempuan[i])
        })
    
    return jsonify({
        "message":"success",
        "data":hasil,
    }), 200

# Menjalankan server
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=3030, debug=True)

# from flask import Flask, jsonify, request
# import numpy as np
# from sklearn.linear_model import LinearRegression

# app = Flask(__name__)

# @app.route('/prediksi', methods=['POST'])
# def prediksi():
#     data = request.json

#     # Validasi input
#     if data is None:
#         return jsonify({"error": "Tidak ada JSON yang dikirim."}), 400

#     if 'year_prediction' not in data:
#         return jsonify({"error": "year_prediction is required"}), 400

#     if 'data_set' not in data:
#         return jsonify({"error": "data_set is required"}), 400

#     data_set = data['data_set']

#     # Ambil data input
#     male = np.array(data_set['maleData'])
#     female = np.array(data_set['femaleData'])
    
#     # Fitur gabungan (male & female) untuk regresi linier berganda
#     X = np.column_stack((male, female))

#     # Target: total populasi (contoh kasus)
#     y = male + female

#     # Melatih model regresi linier berganda
#     model = LinearRegression()
#     model.fit(X, y)

#     # Ambil data prediksi
#     prediksi_input = data['year_prediction']
#     prediksi_male = data.get('male_prediction', [])
#     prediksi_female = data.get('female_prediction', [])

#     if not prediksi_male or not prediksi_female:
#         return jsonify({"error": "male_prediction dan female_prediction harus disediakan"}), 400

#     if len(prediksi_male) != len(prediksi_female) or len(prediksi_male) != len(prediksi_input):
#         return jsonify({"error": "Jumlah elemen pada year_prediction, male_prediction, dan female_prediction harus sama"}), 400

#     X_prediksi = np.column_stack((prediksi_male, prediksi_female))
#     y_prediksi = model.predict(X_prediksi)

#     hasil = []
#     for i, tahun in enumerate(prediksi_input):
#         hasil.append({
#             "tahun": int(tahun),
#             "male_input": prediksi_male[i],
#             "female_input": prediksi_female[i],
#             "prediksi_total": int(y_prediksi[i])
#         })

#     return jsonify({
#         "message": "success",
#         "data": hasil,
#     }), 200

# if __name__ == '__main__':
#     app.run(host='0.0.0.0', port=3030, debug=True)
