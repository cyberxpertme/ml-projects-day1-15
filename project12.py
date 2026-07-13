import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import seaborn as sns

print("=== Customer Segmentation System ===")

# ডেটা বানাও
np.random.seed(42)
n = 200

data = {
    "age": np.concatenate([
        np.random.randint(20, 35, 70),   # তরুণ
        np.random.randint(35, 55, 80),   # মধ্যবয়সী
        np.random.randint(55, 75, 50)    # বয়স্ক
    ]),
    "income": np.concatenate([
        np.random.randint(15, 35, 70),   # কম আয়
        np.random.randint(40, 80, 80),   # মাঝারি আয়
        np.random.randint(60, 120, 50)   # বেশি আয়
    ]),
    "spending": np.concatenate([
        np.random.randint(10, 30, 70),   # কম খরচ
        np.random.randint(30, 70, 80),   # মাঝারি খরচ
        np.random.randint(50, 100, 50)   # বেশি খরচ
    ])
}

df = pd.DataFrame(data)
print("\nগ্রাহকের ডেটা:")
print(df.head())
print(f"\nমোট গ্রাহক: {len(df)}")

# ডেটা Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# সঠিক K খোঁজো (Elbow Method)
inertias = []
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k,
                    random_state=42,
                    n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(k_range, inertias, "bo-")
plt.title("Elbow Method — সঠিক K খোঁজো")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.grid(True)
plt.show()

print("\nElbow দেখে K=3 সবচেয়ে ভালো!")

# K=3 দিয়ে Clustering করো
kmeans = KMeans(n_clusters=3,
                random_state=42,
                n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)

print("\nক্লাস্টার বিতরণ:")
print(df["cluster"].value_counts())

# প্রতিটা ক্লাস্টারের বৈশিষ্ট্য
print("\nপ্রতিটা ক্লাস্টারের গড়:")
print(df.groupby("cluster").mean().round(1))

# গ্রাফ
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
colors = ["red", "green", "blue"]

# Age vs Income
for i in range(3):
    mask = df["cluster"] == i
    axes[0].scatter(
        df[mask]["age"],
        df[mask]["income"],
        c=colors[i],
        label=f"Cluster {i+1}",
        s=50, alpha=0.7
    )
axes[0].set_title("Age vs Income")
axes[0].set_xlabel("Age")
axes[0].set_ylabel("Income (হাজার)")
axes[0].legend()
axes[0].grid(True)

# Income vs Spending
for i in range(3):
    mask = df["cluster"] == i
    axes[1].scatter(
        df[mask]["income"],
        df[mask]["spending"],
        c=colors[i],
        label=f"Cluster {i+1}",
        s=50, alpha=0.7
    )
axes[1].set_title("Income vs Spending")
axes[1].set_xlabel("Income (হাজার)")
axes[1].set_ylabel("Spending (হাজার)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

# ক্লাস্টারের নাম দাও
cluster_names = {0: "তরুণ কম আয়",
                 1: "মধ্যবয়সী মাঝারি আয়",
                 2: "বয়স্ক বেশি আয়"}

print("\n--- গ্রাহক বিভাজন ফলাফল ---")
for cluster, name in cluster_names.items():
    count = len(df[df["cluster"] == cluster])
    avg_income = df[df["cluster"] == cluster]["income"].mean()
    avg_spending = df[df["cluster"] == cluster]["spending"].mean()
    print(f"\nগ্রুপ {cluster+1} ({name}):")
    print(f"  গ্রাহক সংখ্যা: {count}")
    print(f"  গড় আয়: {avg_income:.1f}k")
    print(f"  গড় খরচ: {avg_spending:.1f}k")

# নতুন গ্রাহক কোন গ্রুপে?
print("\n--- নতুন গ্রাহক Predict ---")
new_customers = pd.DataFrame({
    "age": [25, 45, 65],
    "income": [20, 60, 90],
    "spending": [15, 50, 80]
})

new_scaled = scaler.transform(new_customers)
predictions = kmeans.predict(new_scaled)

for i, pred in enumerate(predictions):
    name = cluster_names.get(pred, f"Cluster {pred}")
    print(f"গ্রাহক {i+1}: "
          f"Age={new_customers['age'][i]}, "
          f"Income={new_customers['income'][i]}k "
          f"→ {name}")