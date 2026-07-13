from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("=== House Price Prediction System ===")

# ডেটা বানাও
np.random.seed(42)
n = 100

data = {
    "size": np.random.randint(500, 3000, n),
    "bedrooms": np.random.randint(1, 6, n),
    "age": np.random.randint(1, 30, n),
}
df = pd.DataFrame(data)
df["price"] = (
    df["size"] * 50 +
    df["bedrooms"] * 200000 +
    df["age"] * (-50000) +
    np.random.randint(-500000, 500000, n)
)
df["price"] = (df["price"] / 100000).round(1)

print(f"\nমোট ডেটা: {len(df)} টা বাড়ি")
print(df.head())

# Feature এবং Target
X = df[["size", "bedrooms", "age"]]
y = df["price"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# মডেল
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Evaluation
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"\nRMSE: {rmse:.2f} লাখ")
print(f"R2 Score: {r2:.4f}")

# গ্রাফ
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("House Price Prediction", fontsize=14)

# Correlation Heatmap
sns.heatmap(df.corr(), annot=True, cmap="coolwarm",
            fmt=".2f", ax=axes[0, 0])
axes[0, 0].set_title("Correlation")

# Size vs Price
axes[0, 1].scatter(df["size"], df["price"],
                   color="blue", alpha=0.5)
axes[0, 1].set_title("Size vs Price")
axes[0, 1].set_xlabel("Size (sqft)")
axes[0, 1].set_ylabel("Price (Lakh)")
axes[0, 1].grid(True)

# Actual vs Predicted
axes[1, 0].scatter(y_test, y_pred, color="green", alpha=0.5)
axes[1, 0].plot([y_test.min(), y_test.max()],
                [y_test.min(), y_test.max()],
                "r--", linewidth=2)
axes[1, 0].set_title("Actual vs Predicted")
axes[1, 0].set_xlabel("Actual")
axes[1, 0].set_ylabel("Predicted")
axes[1, 0].grid(True)

# Error Distribution
errors = y_test.values - y_pred
axes[1, 1].hist(errors, bins=20,
                color="orange", edgecolor="black")
axes[1, 1].axvline(x=0, color="red", linewidth=2)
axes[1, 1].set_title("Error Distribution")
axes[1, 1].grid(True)

plt.tight_layout()
plt.show()

# নতুন বাড়ি Predict
print("\n--- নতুন বাড়ির দাম ---")
new_houses = pd.DataFrame({
    "size": [1000, 1500, 2000],
    "bedrooms": [2, 3, 4],
    "age": [5, 10, 3]
})
predictions = model.predict(new_houses)
for i, (_, house) in enumerate(new_houses.iterrows()):
    print(f"বাড়ি {i+1}: {house['size']}sqft, "
          f"{house['bedrooms']}ঘর, {house['age']}বছর "
          f"→ {predictions[i]:.1f} লাখ")