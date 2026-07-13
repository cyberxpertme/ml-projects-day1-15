import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score,
                             confusion_matrix,
                             classification_report)

print("=" * 45)
print("  Disease Prediction System")
print("=" * 45)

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

print(f"\nমোট রোগী: {len(df)}")
print(f"Diabetes: {df['diabetes'].sum()} জন")
print(f"No Diabetes: {len(df) - df['diabetes'].sum()} জন")

# ভিজুয়ালাইজেশন
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Disease Prediction Analysis", fontsize=14)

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

axes[2].bar(["No Diabetes", "Diabetes"],
            [len(df) - df["diabetes"].sum(),
             df["diabetes"].sum()],
            color=["green", "red"])
axes[2].set_title("Distribution")
axes[2].set_ylabel("Count")
axes[2].grid(True)

plt.tight_layout()
plt.show()

# Feature এবং Target
X = df[["age", "bmi", "blood_pressure",
        "glucose", "insulin"]]
y = df["diabetes"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining: {X_train.shape[0]} জন")
print(f"Testing: {X_test.shape[0]} জন")

# Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100, max_depth=5, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

print("\n--- Model Comparison ---")
print(f"Decision Tree: {dt_acc * 100:.1f}%")
print(f"Random Forest: {rf_acc * 100:.1f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, rf_pred, labels=[0, 1])
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
            xticklabels=["No Diabetes", "Diabetes"],
            yticklabels=["No Diabetes", "Diabetes"])
plt.title("Confusion Matrix — Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Feature Importance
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
plt.title("Feature Importance")
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.grid(True)
plt.show()

print("\nFeature Importance:")
print(importance)

# নতুন রোগী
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
          f"Glucose={new_patients['glucose'][i]} "
          f"→ {result} ({confidence:.1f}%)")

print("\n" + "=" * 45)
print(f"Decision Tree Accuracy: {dt_acc * 100:.1f}%")
print(f"Random Forest Accuracy: {rf_acc * 100:.1f}%")
print("Random Forest সবসময় ভালো কারণ:")
print("→ অনেক গাছ → বেশি নির্ভরযোগ্য!")