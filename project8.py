import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score,
                             confusion_matrix,
                             classification_report)

print("=" * 45)
print("  Student Pass/Fail Prediction System")
print("=" * 45)

# ডেটা বানাও
np.random.seed(42)
data = {
    "study_hours": [2, 3, 4, 5, 6, 7, 8, 9,
                    1, 2, 3, 4, 5, 6, 7, 8,
                    1, 2, 3, 5, 6, 7, 8, 9],
    "attendance": [60, 65, 70, 75, 80, 85, 90, 95,
                   50, 55, 60, 65, 70, 75, 80, 85,
                   40, 45, 50, 70, 75, 80, 90, 95],
    "result": [0, 0, 0, 1, 1, 1, 1, 1,
               0, 0, 0, 0, 1, 1, 1, 1,
               0, 0, 0, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)
print(f"\nমোট ছাত্র: {len(df)}")
print(f"Pass: {df['result'].sum()} জন")
print(f"Fail: {len(df) - df['result'].sum()} জন")

# ভিজুয়ালাইজেশন
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Student Pass/Fail Analysis", fontsize=14)

# Scatter Plot
colors = df["result"].map({0: "red", 1: "green"})
axes[0].scatter(df["study_hours"], df["attendance"],
                c=colors, s=100)
axes[0].set_title("Study Hours vs Attendance")
axes[0].set_xlabel("Study Hours")
axes[0].set_ylabel("Attendance %")
axes[0].grid(True)
pass_patch = mpatches.Patch(color="green", label="Pass")
fail_patch = mpatches.Patch(color="red", label="Fail")
axes[0].legend(handles=[pass_patch, fail_patch])

# Count Plot
result_counts = df["result"].value_counts()
axes[1].bar(["Fail", "Pass"],
            [result_counts[0], result_counts[1]],
            color=["red", "green"])
axes[1].set_title("Pass vs Fail Count")
axes[1].set_ylabel("Count")
axes[1].grid(True)

plt.tight_layout()
plt.show()

# Feature এবং Target
X = df[["study_hours", "attendance"]]
y = df["result"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining: {X_train.shape[0]} জন")
print(f"Testing: {X_test.shape[0]} জন")

# মডেল Train করো
model = LogisticRegression()
model.fit(X_train, y_train)
print("\nTraining সম্পন্ন!")

# Predict করো
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.1f}%")

# Classification Report
print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Fail", "Pass"],
    labels=[0, 1]
))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fail", "Pass"],
            yticklabels=["Fail", "Pass"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# নতুন ছাত্র Predict করো
print("\n--- নতুন ছাত্র Predict ---")
new_students = pd.DataFrame({
    "study_hours": [2, 5, 8],
    "attendance": [50, 75, 90]
})

predictions = model.predict(new_students)
proba = model.predict_proba(new_students)

print("\n{:<10} {:<15} {:<12} {:<20}".format(
    "ছাত্র", "পড়াশোনা", "উপস্থিতি", "ফলাফল"))
print("-" * 55)
for i, pred in enumerate(predictions):
    result = "Pass ✅" if pred == 1 else "Fail ❌"
    confidence = proba[i][pred] * 100
    print(f"ছাত্র {i+1}:   "
          f"{new_students['study_hours'][i]} ঘণ্টা       "
          f"{new_students['attendance'][i]}%        "
          f"{result} ({confidence:.1f}%)")

print("\n" + "=" * 45)
print("  সারসংক্ষেপ")
print("=" * 45)
print(f"মডেল: Logistic Regression")
print(f"Accuracy: {accuracy * 100:.1f}%")
print(f"Training Data: {X_train.shape[0]} জন")
print(f"Testing Data: {X_test.shape[0]} জন")