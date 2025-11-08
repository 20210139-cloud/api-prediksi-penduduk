from flask import Flask, request, jsonify
import numpy as np
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

@app.route('/prediksi', methods=['POST'])
def predict_population():
    data = request.get_json()

    # Ambil input dari body json
    year_prediction = np.array(data.get("year_prediction", []))
    data_set = data.get("data_set", {})

    years = np.array(data_set.get("year", []))
    maleData = np.array(data_set.get("maleData", []))
    femaleData = np.array(data_set.get("femaleData", []))

    # Validasi sederhana: pastikan data lengkap
    if len(years) == 0 or len(maleData) == 0 or len(femaleData) == 0 or len(year_prediction) == 0:
        return jsonify({"message": "Invalid input data"}), 400

    # Target total penduduk
    total_population = maleData + femaleData

    # Fitur dan target
    X = np.column_stack((years, maleData, femaleData))
    y = total_population

    # Latih model regresi linier berganda
    model_total = LinearRegression()
    model_total.fit(X, y)

    # Model regresi linier sederhana untuk male dan female berdasarkan tahun
    model_male = LinearRegression().fit(years.reshape(-1,1), maleData)
    model_female = LinearRegression().fit(years.reshape(-1,1), femaleData)

    # Prediksi laki-laki dan perempuan
    male_pred = model_male.predict(year_prediction.reshape(-1,1))
    female_pred = model_female.predict(year_prediction.reshape(-1,1))

    # Gabungkan untuk prediksi total penduduk
    X_pred = np.column_stack((year_prediction, male_pred, female_pred))
    total_pred = model_total.predict(X_pred)

    # Susun hasil
    result = {
        "data": [],
        "message": "success"
    }

    for i, year in enumerate(year_prediction):
        result["data"].append({
            "prediksi_laki_laki": int(round(male_pred[i])),
            "prediksi_perempuan": int(round(female_pred[i])),
            "penduduk": int(round(total_pred[i])),
            "tahun": int(year)
        })

    return jsonify(result)


# Menjalankan server
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=3030, debug=True)