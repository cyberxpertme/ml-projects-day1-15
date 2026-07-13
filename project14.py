import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (train_test_split,
                                     cross_val_score,
                                     GridSearchCV)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score,
                             precision_score,
                             recall_score,
                             f1_score,
                             confusion_matrix,
                             roc_curve,
                             auc,
                             classification_report)
from sklearn.preprocessing import StandardScaler
import seaborn as sns

print("=== Complete Model Evaluation ===")

# Dataset লোড করো
cancer = load_breast_cancer()
X = pd.DataFrame(cancer.data,
                 columns=cancer.feature_names)
y = pd.Series(cancer.target)

print(f"Dataset Shape: {X.shape}")
print(f"Classes: {cancer.target_names}")
print(f"Malignant: {sum(y==0)}, Benign: {sum(y==1)}")

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ধাপ ১ — সব Metrics একসাথে
print("\n--- ধাপ ১: Evaluation Metrics ---")

model = RandomForestClassifier(random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy:  {accuracy * 100:.1f}%")
print(f"Precision: {precision * 100:.1f}%")
print(f"Recall:    {recall * 100:.1f}%")
print(f"F1 Score:  {f1 * 100:.1f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred,
      target_names=cancer.target_names))

# ধাপ ২ — Confusion Matrix
print("\n--- ধাপ ২: Confusion Matrix ---")
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=cancer.target_names,
            yticklabels=cancer.target_names)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("\nConfusion Matrix বুঝো:")
print(f"True Positive (সঠিক Benign): {cm[1][1]}")
print(f"True Negative (সঠিক Malignant): {cm[0][0]}")
print(f"False Positive (ভুল Benign): {cm[0][1]}")
print(f"False Negative (ভুল Malignant): {cm[1][0]}")

# ধাপ ৩ — ROC Curve
print("\n--- ধাপ ৩: ROC Curve ---")
y_prob = model.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color="blue",
         label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], "r--")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.show()

print(f"AUC Score: {roc_auc:.2f}")
print("AUC = 1.0 → পারফেক্ট মডেল")
print("AUC = 0.5 → Random guess")

# ধাপ ৪ — Cross Validation
print("\n--- ধাপ ৪: Cross Validation ---")
cv_scores = cross_val_score(
    RandomForestClassifier(random_state=42),
    X, y, cv=5, scoring="accuracy"
)

print(f"CV Scores: {cv_scores.round(3)}")
print(f"Mean: {cv_scores.mean():.3f}")
print(f"Std: {cv_scores.std():.3f}")

plt.figure(figsize=(8, 5))
plt.bar(range(1, 6), cv_scores * 100,
        color="blue", alpha=0.7)
plt.axhline(y=cv_scores.mean() * 100,
            color="red", linestyle="--",
            label=f"Mean: {cv_scores.mean()*100:.1f}%")
plt.title("5-Fold Cross Validation")
plt.xlabel("Fold")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)
plt.show()

# ধাপ ৫ — Hyperparameter Tuning
print("\n--- ধাপ ৫: Hyperparameter Tuning ---")

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 10],
    "min_samples_split": [2, 5, 10]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train_scaled, y_train)
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best Score: {grid_search.best_score_*100:.1f}%")

best_model = grid_search.best_estimator_
best_pred = best_model.predict(X_test_scaled)
best_acc = accuracy_score(y_test, best_pred)
print(f"Test Accuracy: {best_acc*100:.1f}%")

# ধাপ ৬ — সব মডেলের তুলনা
print("\n--- ধাপ ৬: সব মডেলের তুলনা ---")

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000),
    "Random Forest": RandomForestClassifier(
        random_state=42),
    "SVM": SVC(random_state=42, probability=True)
}

results = []
for name, m in models.items():
    m.fit(X_train_scaled, y_train)
    pred = m.predict(X_test_scaled)
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred)*100,
        "Precision": precision_score(y_test, pred)*100,
        "Recall": recall_score(y_test, pred)*100,
        "F1": f1_score(y_test, pred)*100
    })

results_df = pd.DataFrame(results)
print(results_df.round(1))

# তুলনার গ্রাফ
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(results_df))
width = 0.2

ax.bar(x - width*1.5,
       results_df["Accuracy"], width,
       label="Accuracy", color="blue")
ax.bar(x - width/2,
       results_df["Precision"], width,
       label="Precision", color="green")
ax.bar(x + width/2,
       results_df["Recall"], width,
       label="Recall", color="red")
ax.bar(x + width*1.5,
       results_df["F1"], width,
       label="F1 Score", color="orange")

ax.set_title("Model Comparison")
ax.set_xticks(x)
ax.set_xticklabels(results_df["Model"])
ax.set_ylabel("Score (%)")
ax.legend()
ax.grid(True)
plt.show()