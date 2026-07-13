from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("=== Flower Classification System ===")

# ডেটা লোড
iris = datasets.load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target

print(f"\nমোট ডেটা: {df.shape[0]} টা ফুল")
print(f"ফুলের ধরন: {iris.target_names}")

# Feature এবং Target
X = df[iris.feature_names]
y = df["species"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining: {X_train.shape[0]} টা")
print(f"Testing: {X_test.shape[0]} টা")

# মডেল বানাও এবং Train করো
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)
print("\nমডেল Training সম্পন্ন!")

# Predict করো
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.1f}%")

# গ্রাফ
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Flower Classification Results", fontsize=14)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=iris.target_names,
            yticklabels=iris.target_names,
            ax=axes[0])
axes[0].set_title("Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

# Scatter Plot
colors = ["red", "green", "blue"]
for i in range(3):
    subset = df[df["species"] == i]
    axes[1].scatter(
        subset["sepal length (cm)"],
        subset["petal length (cm)"],
        label=iris.target_names[i],
        color=colors[i]
    )
axes[1].set_title("Sepal vs Petal Length")
axes[1].set_xlabel("Sepal Length")
axes[1].set_ylabel("Petal Length")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

# নতুন ফুল Predict করো
print("\n--- নতুন ফুল Predict ---")
flowers = pd.DataFrame([
    [5.1, 3.5, 1.4, 0.2],
    [6.3, 3.3, 4.7, 1.6],
    [6.7, 3.0, 5.2, 2.3]
], columns=iris.feature_names)

for i, flower in flowers.iterrows():
    pred = model.predict([flower])
    print(f"মাপ: {list(flower.values)} → {iris.target_names[pred[0]]}")