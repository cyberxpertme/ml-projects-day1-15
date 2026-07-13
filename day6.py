from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt    # এটা আছে?
import seaborn as sns              # এটা আছে?

print("Scikit-learn ready!")
from sklearn import datasets
import pandas as pd

# Iris dataset লোড করো
iris = datasets.load_iris()

# DataFrame বানাও
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target

print("প্রথম ৫ সারি:")
print(df.head())

print(f"\nShape: {df.shape}")
print(f"\nফুলের ধরন: {iris.target_names}")

iris = datasets.load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target

# ডেটার তথ্য জানো
print("Shape:", df.shape)
print("\nColumn গুলো:")
print(df.columns)
print("\nডেটার summary:")
print(df.describe())
print("\nকোন ফুল কতটা আছে:")
print(df["species"].value_counts())



# ডেটা দেখো গ্রাফে
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# গ্রাফ ১ — Scatter plot
colors = ["red", "green", "blue"]
for i in range(3):
    subset = df[df["species"] == i]
    axes[0].scatter(
        subset["sepal length (cm)"],
        subset["sepal width (cm)"],
        label=iris.target_names[i],
        color=colors[i]
    )
axes[0].set_title("Sepal Length vs Width")
axes[0].set_xlabel("Sepal Length")
axes[0].set_ylabel("Sepal Width")
axes[0].legend()
axes[0].grid(True)

# গ্রাফ ২ — Heatmap
corr = df.corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", ax=axes[1])
axes[1].set_title("Feature Correlation")

plt.tight_layout()
plt.show()

# Feature এবং Target আলাদা করো
X = df[["sepal length (cm)", "sepal width (cm)",
        "petal length (cm)", "petal width (cm)"]]
y = df["species"]

print("X shape:", X.shape)
print("y shape:", y.shape)

# ডেটা ভাগ করো
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining ডেটা: {X_train.shape}")
print(f"Testing ডেটা: {X_test.shape}")


# মডেল বানাও
model = KNeighborsClassifier(n_neighbors=3)

# মডেল Train করো
model.fit(X_train, y_train)

print("মডেল Training সম্পন্ন!")

# Predict করো
y_pred = model.predict(X_test)

print("\nআসল ফুল:    ", list(y_test[:10]))
print("মডেলের ধারণা:", list(y_pred[:10]))

# Accuracy দেখো
accuracy = accuracy_score(y_test, y_pred)
print(f"\nমডেলের Accuracy: {accuracy * 100:.1f}%")

# নতুন ফুল Predict করো
# এভাবে দাও
import pandas as pd

new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=["sepal length (cm)", "sepal width (cm)",
             "petal length (cm)", "petal width (cm)"]
)
pred = model.predict(new_flower)
print(f"ফুল: {iris.target_names[pred[0]]}")


#confusion matrix 

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.title("Confusion Matrix")
plt.xlabel("মডেলের ধারণা")
plt.ylabel("আসল ফুল")
plt.show()