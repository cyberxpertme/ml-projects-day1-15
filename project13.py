import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import (StandardScaler,
                                   MinMaxScaler,
                                   LabelEncoder)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import seaborn as sns

print("=== Feature Engineering ===")

# ডেটা বানাও
np.random.seed(42)
data = {
    "name": ["Rahim Khan", "Karim Ali",
             "Jamal Hossain", "Ritu Begum",
             "Salam Ahmed"] * 20,
    "age": np.random.randint(20, 60, 100),
    "salary": np.random.randint(20000, 150000, 100),
    "experience": np.random.randint(0, 30, 100),
    "city": np.random.choice(
        ["Dhaka", "CTG", "Sylhet", "Rajshahi"], 100),
    "education": np.random.choice(
        ["SSC", "HSC", "Bachelor", "Masters"], 100),
    "join_date": pd.date_range(
        "2015-01-01", periods=100, freq="ME")
}

df = pd.DataFrame(data)
df["promoted"] = (
    (df["experience"] > 5) &
    (df["salary"] > 50000)
).astype(int)

print("Original ডেটা:")
print(df.head())
print(f"\nShape: {df.shape}")

# ধাপ ১ — Missing Data সামলাও
print("\n--- ধাপ ১: Missing Data ---")
df_missing = df.copy()
df_missing.loc[5:10, "salary"] = np.nan
df_missing.loc[15:20, "age"] = np.nan

print("Missing values:")
print(df_missing.isnull().sum())

# Numerical → গড় দিয়ে পূরণ করো
df_missing["salary"].fillna(
    df_missing["salary"].mean(), inplace=True)
df_missing["age"].fillna(
    df_missing["age"].median(), inplace=True)

print("\nMissing পূরণের পরে:")
print(df_missing.isnull().sum())

# ধাপ ২ — Categorical Encoding
print("\n--- ধাপ ২: Categorical Encoding ---")

# Label Encoding
le = LabelEncoder()
df["city_encoded"] = le.fit_transform(df["city"])
df["education_encoded"] = le.fit_transform(
    df["education"])

print("City Encoding:")
for city, code in zip(le.classes_,
                      range(len(le.classes_))):
    print(f"  {city} → {code}")

# One-Hot Encoding
city_dummies = pd.get_dummies(df["city"],
                               prefix="city")
df = pd.concat([df, city_dummies], axis=1)
print("\nOne-Hot Encoding columns:")
print(city_dummies.columns.tolist())

# ধাপ ৩ — Feature Scaling
print("\n--- ধাপ ৩: Feature Scaling ---")

# Standard Scaling
scaler = StandardScaler()
df["salary_scaled"] = scaler.fit_transform(
    df[["salary"]])

# MinMax Scaling
minmax = MinMaxScaler()
df["age_scaled"] = minmax.fit_transform(
    df[["age"]])

print("Original salary range:",
      df["salary"].min(), "-", df["salary"].max())
print("Scaled salary range:",
      round(df["salary_scaled"].min(), 2),
      "-", round(df["salary_scaled"].max(), 2))

print("\nOriginal age range:",
      df["age"].min(), "-", df["age"].max())
print("MinMax age range:",
      round(df["age_scaled"].min(), 2),
      "-", round(df["age_scaled"].max(), 2))

# ধাপ ৪ — নতুন Feature বানাও
print("\n--- ধাপ ৪: নতুন Feature ---")

# বয়স থেকে generation বানাও
df["generation"] = pd.cut(
    df["age"],
    bins=[0, 30, 45, 60, 100],
    labels=["Young", "Middle", "Senior", "Elder"]
)

# বেতন থেকে category
df["salary_category"] = pd.cut(
    df["salary"],
    bins=[0, 40000, 80000, 150000],
    labels=["Low", "Medium", "High"]
)

# অভিজ্ঞতা থেকে level
df["exp_level"] = pd.cut(
    df["experience"],
    bins=[0, 2, 5, 10, 30],
    labels=["Junior", "Mid", "Senior", "Expert"]
)

print("নতুন Feature গুলো:")
print(df[["age", "generation",
          "salary", "salary_category",
          "experience", "exp_level"]].head(10))

# ধাপ ৫ — Date থেকে Feature বানাও
print("\n--- ধাপ ৫: Date Feature ---")
df["join_year"] = df["join_date"].dt.year
df["join_month"] = df["join_date"].dt.month
df["years_worked"] = 2024 - df["join_year"]

print(df[["join_date", "join_year",
          "join_month", "years_worked"]].head())

# ধাপ ৬ — Feature Selection
print("\n--- ধাপ ৬: Feature Selection ---")

features = ["age", "salary", "experience",
            "city_encoded", "education_encoded"]
X = df[features]
y = df["promoted"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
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

accuracy = accuracy_score(y_test,
                          model.predict(X_test))
print(f"\nModel Accuracy: {accuracy * 100:.1f}%")