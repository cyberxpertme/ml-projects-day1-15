import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score,
                             confusion_matrix,
                             classification_report,
                             f1_score)
from sklearn.preprocessing import StandardScaler

print("=" * 50)
print("  Titanic Survival Prediction System")
print("=" * 50)

# ============================================
# ধাপ ১ — ডেটা লোড করো
# ============================================
print("\n--- ধাপ ১: ডেটা লোড ---")

titanic = sns.load_dataset("titanic")
df = titanic.copy()

print(f"Shape: {df.shape}")
print(f"\nColumns:\n{df.columns.tolist()}")
print(f"\nপ্রথম ৫ সারি:")
print(df.head())

# ============================================
# ধাপ ২ — ডেটা বিশ্লেষণ
# ============================================
print("\n--- ধাপ ২: ডেটা বিশ্লেষণ ---")

print(f"\nMissing Values:")
print(df.isnull().sum())

print(f"\nBasic Stats:")
print(df.describe())

print(f"\nবেঁচে ছিলো: {df['survived'].sum()} জন")
print(f"মারা গেছে: {len(df) - df['survived'].sum()} জন")

# ============================================
# ধাপ ৩ — ডেটা ভিজুয়ালাইজ করো
# ============================================
print("\n--- ধাপ ৩: ভিজুয়ালাইজেশন ---")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle("Titanic Data Analysis", fontsize=16)

# বেঁচে থাকার হার
sns.countplot(x="survived", data=df,
              palette=["red", "green"],
              ax=axes[0, 0])
axes[0, 0].set_title("Survival Count")
axes[0, 0].set_xticklabels(["Died", "Survived"])

# লিঙ্গ অনুযায়ী
sns.countplot(x="sex", hue="survived",
              data=df,
              palette=["red", "green"],
              ax=axes[0, 1])
axes[0, 1].set_title("Survival by Gender")
axes[0, 1].legend(["Died", "Survived"])

# Class অনুযায়ী
sns.countplot(x="pclass", hue="survived",
              data=df,
              palette=["red", "green"],
              ax=axes[0, 2])
axes[0, 2].set_title("Survival by Class")
axes[0, 2].legend(["Died", "Survived"])

# বয়স বিতরণ
df["age"].dropna().hist(bins=20,
                         ax=axes[1, 0],
                         color="blue",
                         edgecolor="black")
axes[1, 0].set_title("Age Distribution")
axes[1, 0].set_xlabel("Age")

# ভাড়া বিতরণ
df["fare"].hist(bins=20,
                ax=axes[1, 1],
                color="green",
                edgecolor="black")
axes[1, 1].set_title("Fare Distribution")
axes[1, 1].set_xlabel("Fare")

# বয়স vs ভাড়া
colors = df["survived"].map({0: "red", 1: "green"})
axes[1, 2].scatter(df["age"], df["fare"],
                   c=colors, alpha=0.5, s=20)
axes[1, 2].set_title("Age vs Fare")
axes[1, 2].set_xlabel("Age")
axes[1, 2].set_ylabel("Fare")

plt.tight_layout()
plt.show()

# ============================================
# ধাপ ৪ — Feature Engineering
# ============================================
print("\n--- ধাপ ৪: Feature Engineering ---")

df_clean = df.copy()

# Missing data পূরণ করো
df_clean["age"].fillna(
    df_clean["age"].median(), inplace=True)
df_clean["fare"].fillna(
    df_clean["fare"].median(), inplace=True)
df_clean["embarked"].fillna(
    df_clean["embarked"].mode()[0], inplace=True)

print("Missing পূরণের পরে:")
print(df_clean.isnull().sum())

# Categorical Encoding
le = LabelEncoder()
df_clean["sex_encoded"] = le.fit_transform(
    df_clean["sex"])
df_clean["embarked_encoded"] = le.fit_transform(
    df_clean["embarked"])

# নতুন Feature বানাও
df_clean["family_size"] = (df_clean["sibsp"] +
                            df_clean["parch"] + 1)
df_clean["is_alone"] = (
    df_clean["family_size"] == 1).astype(int)
df_clean["age_group"] = pd.cut(
    df_clean["age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=[1, 2, 3, 4, 5]
).astype(int)

print("\nনতুন Feature গুলো:")
print(df_clean[["family_size",
                "is_alone",
                "age_group"]].head())

# ============================================
# ধাপ ৫ — Feature Selection
# ============================================
print("\n--- ধাপ ৫: Feature Selection ---")

features = ["pclass", "age", "fare",
            "sex_encoded", "embarked_encoded",
            "family_size", "is_alone", "age_group"]

X = df_clean[features]
y = df_clean["survived"]

print(f"Features: {features}")
print(f"X Shape: {X.shape}")
print(f"y Shape: {y.shape}")

# ============================================
# ধাপ ৬ — Train/Test Split
# ============================================
print("\n--- ধাপ ৬: Train/Test Split ---")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training: {X_train.shape[0]} জন")
print(f"Testing: {X_test.shape[0]} জন")

# ============================================
# ধাপ ৭ — সব মডেল Train করো
# ============================================
print("\n--- ধাপ ৭: Model Training ---")

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42),
    "SVM": SVC(kernel="rbf", random_state=42,
               probability=True)
}

results = []
trained_models = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    results.append({
        "Model": name,
        "Accuracy": acc * 100,
        "F1 Score": f1 * 100
    })
    trained_models[name] = model
    print(f"{name}: Accuracy={acc*100:.1f}% "
          f"F1={f1*100:.1f}%")

# ============================================
# ধাপ ৮ — সেরা মডেল বেছে নাও
# ============================================
print("\n--- ধাপ ৮: Best Model ---")

results_df = pd.DataFrame(results)
best_idx = results_df["Accuracy"].idxmax()
best_model_name = results_df.loc[best_idx, "Model"]
best_accuracy = results_df.loc[best_idx, "Accuracy"]

print(f"সেরা মডেল: {best_model_name}")
print(f"Accuracy: {best_accuracy:.1f}%")

best_model = trained_models[best_model_name]
best_pred = best_model.predict(X_test_scaled)

# ============================================
# ধাপ ৯ — ফলাফল ভিজুয়ালাইজ করো
# ============================================
print("\n--- ধাপ ৯: Results Visualization ---")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Model Results", fontsize=14)

# Confusion Matrix
cm = confusion_matrix(y_test, best_pred)
sns.heatmap(cm, annot=True, fmt="d",
            cmap="Blues",
            xticklabels=["Died", "Survived"],
            yticklabels=["Died", "Survived"],
            ax=axes[0])
axes[0].set_title(f"Confusion Matrix\n"
                  f"({best_model_name})")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

# Model Comparison
axes[1].bar(results_df["Model"],
            results_df["Accuracy"],
            color=["blue", "green",
                   "red", "orange"])
axes[1].set_title("Model Accuracy Comparison")
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_ylim([0, 110])
for i, acc in enumerate(results_df["Accuracy"]):
    axes[1].text(i, acc + 1,
                 f"{acc:.1f}%",
                 ha="center")
plt.setp(axes[1].xaxis.get_majorticklabels(),
         rotation=15)
axes[1].grid(True)

# Feature Importance
rf_model = trained_models["Random Forest"]
importance = pd.DataFrame({
    "feature": features,
    "importance": rf_model.feature_importances_
}).sort_values("importance", ascending=True)

axes[2].barh(importance["feature"],
             importance["importance"],
             color="purple")
axes[2].set_title("Feature Importance\n"
                  "(Random Forest)")
axes[2].set_xlabel("Importance")
axes[2].grid(True)

plt.tight_layout()
plt.show()

# ============================================
# ধাপ ১০ — নতুন যাত্রী Predict করো
# ============================================
print("\n--- ধাপ ১০: নতুন যাত্রী Predict ---")

new_passengers = pd.DataFrame({
    "pclass": [1, 3, 2],
    "age": [25, 35, 8],
    "fare": [100, 10, 50],
    "sex_encoded": [1, 0, 0],
    "embarked_encoded": [0, 1, 0],
    "family_size": [1, 4, 3],
    "is_alone": [1, 0, 0],
    "age_group": [3, 3, 1]
})

descriptions = [
    "১ম শ্রেণী, ২৫ বছর, একা, পুরুষ",
    "৩য় শ্রেণী, ৩৫ বছর, পরিবার, মহিলা",
    "২য় শ্রেণী, ৮ বছর, শিশু, মেয়ে"
]

new_scaled = scaler.transform(new_passengers)
predictions = best_model.predict(new_scaled)
proba = best_model.predict_proba(new_scaled)

print(f"\nমডেল: {best_model_name}")
print("-" * 50)
for i, pred in enumerate(predictions):
    result = "বেঁচে ছিলো ✅" if pred == 1 else "মারা গেছে ❌"
    confidence = proba[i][pred] * 100
    print(f"\nযাত্রী {i+1}: {descriptions[i]}")
    print(f"ফলাফল: {result} ({confidence:.1f}% confident)")

# ============================================
# ফাইনাল সারসংক্ষেপ
# ============================================
print("\n" + "=" * 50)
print("  প্রজেক্ট সারসংক্ষেপ")
print("=" * 50)
print(f"মোট ডেটা: {len(df)} জন যাত্রী")
print(f"Feature সংখ্যা: {len(features)}")
print(f"সেরা মডেল: {best_model_name}")
print(f"সেরা Accuracy: {best_accuracy:.1f}%")
print("\nML Pipeline সম্পন্ন!")
print("Data → Clean → Engineer → Train → Evaluate → Predict")