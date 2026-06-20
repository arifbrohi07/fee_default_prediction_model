# ==========================================
# FEE DEFAULT PREDICTION USING CLASSIFICATION
# Dataset: university_data.csv
# ==========================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# LOAD DATASET
# ==========================================

print("Loading Dataset...")

df = pd.read_csv("university_dataset.csv")

print("\nDataset Shape:", df.shape)
print("\nFirst 5 Records:")
print(df.head())

# ==========================================
# CREATE TARGET VARIABLE
# (Demo Purpose - Since dataset has no Fee_Status)
# ==========================================

np.random.seed(42)

df["Fee_Status"] = np.where(
    (df["CGPA"] < 2.5) & (df["Scholarship"] == "No"),
    "Default",
    "Paid"
)

print("\nTarget Variable Created Successfully")

# ==========================================
# DROP UNNECESSARY COLUMNS
# ==========================================

columns_to_drop = [
    "StudentID",
    "FirstName",
    "LastName",
    "Email",
    "Phone",
    "DateOfBirth",
    "EnrollmentDate"
]

df.drop(columns=columns_to_drop, inplace=True, errors="ignore")

# ==========================================
# ENCODE CATEGORICAL FEATURES
# ==========================================

encoders = {}

for column in df.columns:
    if df[column].dtype == "object":
        encoder = LabelEncoder()
        df[column] = encoder.fit_transform(df[column].astype(str))
        encoders[column] = encoder

# ==========================================
# HANDLE MISSING VALUES
# ==========================================

df.fillna(0, inplace=True)

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df.drop("Fee_Status", axis=1)
y = df["Fee_Status"]

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================================
# FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==========================================
# MODEL TRAINING
# ==========================================

print("\nTraining Random Forest Classifier...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model Training Completed!")

# ==========================================
# PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# ACCURACY
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy Score:")
print(round(accuracy * 100, 2), "%")

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Fee Default Prediction")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop Important Features:")
print(importance)

plt.figure(figsize=(10, 6))

sns.barplot(
    x="Importance",
    y="Feature",
    data=importance
)

plt.title("Feature Importance")
plt.tight_layout()
plt.show()

# ==========================================
# SAMPLE PREDICTION
# ==========================================

sample_student = X.iloc[[0]]

sample_student_scaled = scaler.transform(sample_student)

prediction = model.predict(sample_student_scaled)

result = "Default" if prediction[0] == 0 else "Paid"

print("\nSample Student Prediction:", result)

print("\nProject Completed Successfully!")