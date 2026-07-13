from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("Linear Regression ready!")

# বাড়ির ডেটা বানাও
np.random.seed(42)
n = 100

data = {
    "size": np.random.randint(500, 3000, n),
    "bedrooms": np.random.randint(1, 6, n),
    "age": np.random.randint(1, 30, n),
}

df = pd.DataFrame(data)

# দাম বানাও
# বড় বাড়ি = বেশি দাম, পুরোনো = কম দাম
df["price"] = (
    df["size"] * 50 +
    df["bedrooms"] * 200000 +
    df["age"] * (-50000) +
    np.random.randint(-500000, 500000, n)
)

# দাম লাখে রূপান্তর
df["price"] = (df["price"] / 100000).round(1)

print("প্রথম ৫ সারি:")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nSummary:")
print(df.describe())

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# আকার vs দাম
axes[0].scatter(df["size"], df["price"], color="blue", alpha=0.5)
axes[0].set_title("Size vs Price")
axes[0].set_xlabel("Size (sqft)")
axes[0].set_ylabel("Price (Lakh)")
axes[0].grid(True)

# ঘর vs দাম
axes[1].scatter(df["bedrooms"], df["price"], color="green", alpha=0.5)
axes[1].set_title("Bedrooms vs Price")
axes[1].set_xlabel("Bedrooms")
axes[1].set_ylabel("Price (Lakh)")
axes[1].grid(True)

# বয়স vs দাম
axes[2].scatter(df["age"], df["price"], color="red", alpha=0.5)
axes[2].set_title("Age vs Price")
axes[2].set_xlabel("Age (years)")
axes[2].set_ylabel("Price (Lakh)")
axes[2].grid(True)

plt.tight_layout()
plt.show()


#Correlation
plt.figure(figsize=(8, 6))
corr = df.corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation")
plt.show()

print("\nCorrelation with Price:")
print(df.corr()["price"].sort_values(ascending=False))


# Feature এবং Target Train/Test Split
X = df[["size", "bedrooms", "age"]]
y = df["price"]

print("X shape:", X.shape)
print("y shape:", y.shape)

# ডেটা ভাগ করো
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining: {X_train.shape[0]} টা বাড়ি")
print(f"Testing: {X_test.shape[0]} টা বাড়ি")

# মডেল বানাও
model = LinearRegression()

# মডেল Train করো
model.fit(X_train, y_train)

print("মডেল Training সম্পন্ন!")
print(f"\nCoefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"  {feature}: {coef:.4f}")
print(f"Intercept: {model.intercept_:.4f}")


# Predict করো
y_pred = model.predict(X_test)

# Error মাপো
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.2f} লাখ")
print(f"R2 Score: {r2:.4f}")

print("\nআসল দাম vs মডেলের ধারণা:")
comparison = pd.DataFrame({
    "আসল দাম": y_test.values[:10],
    "মডেলের ধারণা": y_pred[:10].round(1)
})
print(comparison)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# আসল vs Predicted
axes[0].scatter(y_test, y_pred, color="blue", alpha=0.5)
axes[0].plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()],
             "r--", linewidth=2)
axes[0].set_title("Actual vs Predicted Price")
axes[0].set_xlabel("Actual Price (Lakh)")
axes[0].set_ylabel("Predicted Price (Lakh)")
axes[0].grid(True)

# Error Distribution
errors = y_test.values - y_pred
axes[1].hist(errors, bins=20, color="green", edgecolor="black")
axes[1].set_title("Error Distribution")
axes[1].set_xlabel("Error (Lakh)")
axes[1].set_ylabel("Count")
axes[1].axvline(x=0, color="red", linewidth=2)
axes[1].grid(True)

plt.tight_layout()
plt.show()