import numpy as np   #SVM (Support Vector Machine)
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score,
                             confusion_matrix,
                             classification_report)
import seaborn as sns

print("=== Email Spam Detector ===")

# ডেটা বানাও
np.random.seed(42)
n = 300

data = {
    "word_count": np.random.randint(10, 500, n),
    "special_chars": np.random.randint(0, 50, n),
    "capitals": np.random.randint(0, 100, n),
    "links": np.random.randint(0, 20, n),
    "exclamation": np.random.randint(0, 30, n),
}

df = pd.DataFrame(data)

# Target বানাও
df["spam"] = (
    (df["special_chars"] > 25) |
    (df["exclamation"] > 15) &
    (df["links"] > 10)
).astype(int)

print("\nEmail ডেটা:")
print(df.head())
print(f"\nSpam: {df['spam'].sum()} টা")
print(f"Not Spam: {len(df) - df['spam'].sum()} টা")

# ডেটা ভিজুয়ালাইজ করো
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

colors = df["spam"].map({0: "green", 1: "red"})

axes[0].scatter(df["special_chars"],
                df["exclamation"],
                c=colors, s=30, alpha=0.6)
axes[0].set_title("Special Chars vs Exclamation")
axes[0].set_xlabel("Special Characters")
axes[0].set_ylabel("Exclamation Marks")
axes[0].grid(True)

axes[1].scatter(df["links"], df["capitals"],
                c=colors, s=30, alpha=0.6)
axes[1].set_title("Links vs Capitals")
axes[1].set_xlabel("Links")
axes[1].set_ylabel("Capital Letters")
axes[1].grid(True)

import matplotlib.patches as mpatches
spam = mpatches.Patch(color="red", label="Spam")
not_spam = mpatches.Patch(color="green", label="Not Spam")
axes[0].legend(handles=[spam, not_spam])
axes[1].legend(handles=[spam, not_spam])

plt.tight_layout()
plt.show()

# Feature এবং Target
X = df[["word_count", "special_chars",
        "capitals", "links", "exclamation"]]
y = df["spam"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# SVM এর জন্য Scaling দরকার!
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining: {X_train.shape[0]} টা email")
print(f"Testing: {X_test.shape[0]} টা email")

# SVM মডেল
model = SVC(kernel="rbf", random_state=42,
            probability=True)
model.fit(X_train_scaled, y_train)
print("\nTraining সম্পন্ন!")

# Predict করো
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.1f}%")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred,
      target_names=["Not Spam", "Spam"]))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
            xticklabels=["Not Spam", "Spam"],
            yticklabels=["Not Spam", "Spam"])
plt.title("Confusion Matrix — Spam Detector")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# সব মডেলের তুলনা
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42),
    "Random Forest": RandomForestClassifier(
        random_state=42),
    "SVM": SVC(kernel="rbf", random_state=42)
}

print("\n--- সব মডেলের তুলনা ---")
results = []
for name, m in models.items():
    m.fit(X_train_scaled, y_train)
    pred = m.predict(X_test_scaled)
    acc = accuracy_score(y_test, pred)
    results.append({"Model": name,
                    "Accuracy": acc * 100})
    print(f"{name}: {acc * 100:.1f}%")

# তুলনার গ্রাফ
results_df = pd.DataFrame(results)
plt.figure(figsize=(10, 6))
plt.bar(results_df["Model"],
        results_df["Accuracy"],
        color=["blue", "green", "red", "orange"])
plt.title("Model Comparison")
plt.xlabel("Model")
plt.ylabel("Accuracy (%)")
plt.ylim([0, 110])
plt.grid(True)
for i, acc in enumerate(results_df["Accuracy"]):
    plt.text(i, acc + 1, f"{acc:.1f}%",
             ha="center", fontsize=11)
plt.show()

# নতুন Email Predict করো
print("\n--- নতুন Email Predict ---")
new_emails = pd.DataFrame({
    "word_count": [200, 50, 300],
    "special_chars": [5, 30, 40],
    "capitals": [10, 50, 80],
    "links": [2, 15, 18],
    "exclamation": [3, 20, 25]
})

new_scaled = scaler.transform(new_emails)
predictions = model.predict(new_scaled)
proba = model.predict_proba(new_scaled)

for i, pred in enumerate(predictions):
    result = "SPAM" if pred == 1 else "Not Spam"
    confidence = proba[i][pred] * 100
    print(f"Email {i+1}: "
          f"Special={new_emails['special_chars'][i]}, "
          f"Links={new_emails['links'][i]}, "
          f"Exclamation={new_emails['exclamation'][i]} "
          f"→ {result} ({confidence:.1f}%)")