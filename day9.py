import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

print("=== Loan Approval System ===")


np.random.seed(42)
data = {
    "income": [20, 35, 50, 65, 80, 95, 110, 125,
               15, 30, 45, 60, 75, 90, 105, 120,
               25, 40, 55, 70, 85, 100, 115, 130],
    "credit_score": [500, 550, 600, 650, 700, 750, 800, 850,
                     480, 520, 580, 630, 680, 730, 780, 830,
                     510, 560, 610, 660, 710, 760, 810, 860],
    "loan_amount": [100, 150, 200, 250, 300, 350, 400, 450,
                    80, 120, 180, 220, 280, 320, 380, 420,
                    90, 140, 190, 240, 290, 340, 390, 440],
    "approved": [0, 0, 0, 1, 1, 1, 1, 1,
                 0, 0, 0, 0, 1, 1, 1, 1,
                 0, 0, 1, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)
print("\nলোনের ডেটা:")
print(df.head(8))
print(f"\nApproved: {df['approved'].sum()} জন")
print(f"Rejected: {len(df) - df['approved'].sum()} জন")


#make visualize

import matplotlib.patches as mpatches

plt.figure(figsize=(8, 6))
colors = df["approved"].map({0: "red", 1: "green"})
plt.scatter(df["income"], df["credit_score"],
            c=colors, s=100)
plt.title("Income vs Credit Score")
plt.xlabel("Income (হাজার টাকা)")
plt.ylabel("Credit Score")
plt.grid(True)
approved = mpatches.Patch(color="green", label="Approved")
rejected = mpatches.Patch(color="red", label="Rejected")
plt.legend(handles=[approved, rejected])
plt.show()



#make model

X = df[["income", "credit_score", "loan_amount"]]
y = df["approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(max_depth=3,
                                random_state=42)
model.fit(X_train, y_train)
print("Training সম্পন্ন!")

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.1f}%")

#Decision Tree 

plt.figure(figsize=(15, 8))
plot_tree(model,
          feature_names=["income",
                         "credit_score",
                         "loan_amount"],
          class_names=["Rejected", "Approved"],
          filled=True,
          rounded=True)
plt.title("Decision Tree — Loan Approval")
plt.show()


#feature important

importance = pd.DataFrame({
    "feature": ["income", "credit_score", "loan_amount"],
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

plt.figure(figsize=(8, 5))
plt.bar(importance["feature"],
        importance["importance"],
        color=["blue", "green", "red"])
plt.title("Feature Importance")
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.grid(True)
plt.show()

print("\nFeature Importance:")
print(importance)

#new application 

print("\n--- নতুন লোন আবেদন ---")
new_applications = pd.DataFrame({
    "income": [25, 70, 110],
    "credit_score": [520, 680, 800],
    "loan_amount": [100, 250, 400]
})

predictions = model.predict(new_applications)
proba = model.predict_proba(new_applications)

for i, pred in enumerate(predictions):
    result = "Approved ✅" if pred == 1 else "Rejected ❌"
    confidence = proba[i][pred] * 100
    print(f"আবেদন {i+1}: "
          f"Income={new_applications['income'][i]}k, "
          f"Score={new_applications['credit_score'][i]}, "
          f"Loan={new_applications['loan_amount'][i]}k "
          f"→ {result} ({confidence:.1f}%)")