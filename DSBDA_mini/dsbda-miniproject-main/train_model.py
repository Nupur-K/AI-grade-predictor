import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv('student_performance_data.csv')

print("✅ Dataset Loaded")
print(df.head())

# =========================
# ENCODE TARGET COLUMN
# =========================
le_grade = LabelEncoder()

df['grade_encoded'] = le_grade.fit_transform(df['grade'])


# =========================
# FEATURE SELECTION
# =========================
features = [
    'study_hours_per_day',
    'attendance_percentage',
    'assignment_score',
    'midterm_score',
    'final_exam_score',
    'participation_score',
    'sleep_hours'
]

X = df[features]

y = df['grade_encoded']

print("\n✅ Features Used:")
print(features)

print("\n✅ Total Features:", len(features))

# =========================
# FEATURE SCALING
# =========================
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# RANDOM FOREST MODEL
# =========================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced'
)

# =========================
# TRAIN MODEL
# =========================
model.fit(X_train, y_train)

print("\n✅ Model Training Completed")

# =========================
# PREDICTIONS
# =========================
y_pred = model.predict(X_test)

# =========================
# ACCURACY
# =========================
accuracy = accuracy_score(y_test, y_pred)

print("\n✅ Accuracy:", accuracy)

# =========================
# CLASSIFICATION REPORT
# =========================
print("\n✅ Classification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=le_grade.classes_,
        zero_division=0
    )
)

# =========================
# SAVE FILES
# =========================
joblib.dump(model, 'rf_model.pkl')

joblib.dump(scaler, 'scaler.pkl')

joblib.dump(le_grade, 'le_grade.pkl')

print("\n✅ Model Files Saved")
print("• rf_model.pkl")
print("• scaler.pkl")
print("• le_grade.pkl")