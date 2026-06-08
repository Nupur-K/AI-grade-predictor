from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import sqlite3
import numpy as np

app = Flask(__name__)

# =========================
# LOAD MODEL FILES
# =========================
try:
    model = joblib.load('rf_model.pkl')
    scaler = joblib.load('scaler.pkl')
    le_grade = joblib.load('le_grade.pkl')

    print("✅ Models loaded successfully")

except Exception as e:
    print("❌ Error loading model files")
    print(e)
    exit(1)

# =========================
# CREATE DATABASE
# =========================
def create_db():

    conn = sqlite3.connect('database.db')

    conn.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            features TEXT,
            prediction TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    conn.commit()
    conn.close()

    print("✅ Database created/verified")

create_db()

# =========================
# HOME PAGE
# =========================
@app.route('/')
def index():
    return render_template('index.html')

# =========================
# PREDICTION API
# =========================
@app.route('/predict', methods=['POST'])
def predict():

    try:

        data = request.json['features']

        features = np.array([[
            float(data['study_hours_per_day']),
            float(data['attendance_percentage']),
            float(data['assignment_score']),
            float(data['midterm_score']),
            float(data['final_exam_score']),
            float(data['participation_score']),
            float(data['sleep_hours'])
        ]])

        features_scaled = scaler.transform(features)

        pred_idx = model.predict(features_scaled)[0]

        prediction = le_grade.inverse_transform([pred_idx])[0]

        conn = sqlite3.connect('database.db')

        conn.execute(
            "INSERT INTO predictions (features, prediction) VALUES (?, ?)",
            (str(data), prediction)
        )

        conn.commit()
        conn.close()

        return jsonify({
            'prediction': prediction
        })

    except Exception as e:

        return jsonify({
            'error': str(e)
        })

# =========================
# RUN APP
# =========================
if __name__ == '__main__':

    print("🚀 Starting Flask server...")
    print("🌐 Open: http://127.0.0.1:5000")

    app.run(
        debug=True,
        host='0.0.0.0',
        port=5000
    )