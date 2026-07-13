from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd 
import numpy as np 
print("Student Pass / fail prediction ")


np.random.seed(42)

date ={
    "study_hours" : [2, 3, 4, 5, 6, 7, 8, 9,
                    1, 2, 3, 4, 5, 6, 7, 8,
                    1, 2, 3, 5, 6, 7, 8, 9],
    "attendance": [60, 65, 70, 75, 80, 85, 90, 95,
                   50, 55, 60, 65, 70, 75, 80, 85,
                   40, 45, 50, 70, 75, 80, 90, 95],
    "result": [0, 0, 0, 1, 1, 1, 1, 1,
               0, 0, 0, 0, 1, 1, 1, 1,
               0, 0, 0, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(date)

print("\nData")
print(df.head(10))
print(f"\nPass: {df['result'].sum()} person")
print(f"Fail: {len(df) - df ['result'].sum()}person")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ডেটা ভিজুয়ালাইজ করো
plt.figure(figsize=(8, 6))
colors = df["result"].map({0: "red", 1: "green"})
plt.scatter(df["study_hours"], df["attendance"],
            c=colors, s=100)
plt.title("Study Hours vs Attendance")
plt.xlabel("Study Hours")
plt.ylabel("Attendance %")
plt.grid(True)

pass_patch = mpatches.Patch(color="green", label="Pass")
fail_patch = mpatches.Patch(color="red", label="Fail")
plt.legend(handles=[pass_patch, fail_patch])
plt.show()


# Feature এবং Target আলাদা করো
X = df[["study_hours", "attendance"]]
y = df["result"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training: {X_train.shape[0]} জন")
print(f"Testing: {X_test.shape[0]} জন")

# মডেল বানাও এবং Train করো
model = LogisticRegression()
model.fit(X_train, y_train)
print("\nTraining সম্পন্ন!")

# Predict করো
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.1f}%")

# আসল vs অনুমান
print("\nআসল vs মডেলের ধারণা:")
for i in range(len(y_test)):
    actual = list(y_test)[i]
    predicted = y_pred[i]
    actual_text = "Pass" if actual == 1 else "Fail"
    predicted_text = "Pass" if predicted == 1 else "Fail"
    status = "✅" if actual == predicted else "❌"
    print(f"আসল: {actual_text} → "
          f"অনুমান: {predicted_text} {status}")

  # নতুন ছাত্র Predict করো
print("\n--- নতুন ছাত্র Predict ---")
new_students = pd.DataFrame({
    "study_hours": [2, 5, 8],
    "attendance": [50, 75, 90]
})

predictions = model.predict(new_students)
proba = model.predict_proba(new_students)

for i, pred in enumerate(predictions):
    result = "Pass" if pred == 1 else "Fail"
    confidence = proba[i][pred] * 100
    print(f"ছাত্র {i+1}: "
          f"পড়াশোনা={new_students['study_hours'][i]} ঘণ্টা, "
          f"উপস্থিতি={new_students['attendance'][i]}% "
          f"→ {result} ({confidence:.1f}% confident)")        

import seaborn as sns
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred , labels=[0,1]) 

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fail", "Pass"],
            yticklabels=["Fail", "Pass"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()