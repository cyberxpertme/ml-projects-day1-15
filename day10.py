import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score,
                             confusion_matrix,
                             classification_report)

print("=== Disease Prediction System ===")


#make Data
np.random.seed(42)
n = 200

data = {
    "age": np.random.randint(20, 80, n),
    "bmi": np.random.uniform(18, 40, n),
    "blood_pressure": np.random.randint(60, 140, n),
    "glucose": np.random.randint(70, 200, n),
    "insulin": np.random.randint(10, 200, n),
}

df = pd.DataFrame(data)
df["diabetes"] = (
    (df["glucose"] > 140) |
    (df["bmi"] > 30) &
    (df["age"] > 45)
).astype(int)

print("\nডেটা:")
print(df.head())
print(f"\nDiabetes: {df['diabetes'].sum()} জন")
print(f"No Diabetes: {len(df) - df['diabetes'].sum()} জন")


#make visualization

import matplotlib.patches as mpatches

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
colors = df["diabetes"].map({0: "green", 1: "red"})

axes[0].scatter(df["glucose"], df["bmi"],
                c=colors, s=50, alpha=0.6)
axes[0].set_title("Glucose vs BMI")
axes[0].set_xlabel("Glucose")
axes[0].set_ylabel("BMI")
axes[0].grid(True)

axes[1].scatter(df["age"], df["blood_pressure"],
                c=colors, s=50, alpha=0.6)
axes[1].set_title("Age vs Blood Pressure")
axes[1].set_xlabel("Age")
axes[1].set_ylabel("Blood Pressure")
axes[1].grid(True)

d = mpatches.Patch(color="red", label="Diabetes")
nd = mpatches.Patch(color="green", label="No Diabetes")
axes[0].legend(handles=[d, nd])
axes[1].legend(handles=[d, nd])

plt.tight_layout()
plt.show()

#make model

X = df[["age", "bmi", "blood_pressure",
        "glucose", "insulin"]]
y = df["diabetes"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)

# Decision Tree তুলনার জন্য
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
dt_accuracy = accuracy_score(y_test, dt_pred)

print("\n--- Model Comparison ---")
print(f"Decision Tree: {dt_accuracy * 100:.1f}%")
print(f"Random Forest: {rf_accuracy * 100:.1f}%")

#feature Importance

importance = pd.DataFrame({
    "feature": ["age", "bmi", "blood_pressure",
                "glucose", "insulin"],
    "importance": rf_model.feature_importances_
}).sort_values("importance", ascending=False)

plt.figure(figsize=(8, 5))
plt.bar(importance["feature"],
        importance["importance"],
        color=["red", "blue", "green",
               "orange", "purple"])
plt.title("Feature Importance — Random Forest")
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.grid(True)
plt.show()

print("\nFeature Importance:")
print(importance)

#new patiant predict

print("\n--- নতুন রোগী Predict ---")
new_patients = pd.DataFrame({
    "age": [35, 55, 70],
    "bmi": [22, 32, 38],
    "blood_pressure": [70, 90, 110],
    "glucose": [100, 150, 180],
    "insulin": [50, 100, 150]
})

predictions = rf_model.predict(new_patients)
proba = rf_model.predict_proba(new_patients)

for i, pred in enumerate(predictions):
    result = "Diabetes ❌" if pred == 1 else "No Diabetes ✅"
    confidence = proba[i][pred] * 100
    print(f"রোগী {i+1}: "
          f"Age={new_patients['age'][i]}, "
          f"BMI={new_patients['bmi'][i]:.0f}, "
          f"Glucose={new_patients['glucose'][i]} "
          f"→ {result} ({confidence:.1f}%)")