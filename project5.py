import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ডেটা
data = {
    "name": ["Rahim", "Karim", "Jamal", "Ritu", "Salam",
             "Hasan", "Mitu", "Rakib", "Sonia", "Fahim"],
    "math": [80, 90, 75, 70, 85, 60, 95, 72, 88, 65],
    "english": [75, 85, 90, 80, 80, 70, 88, 78, 92, 68],
    "science": [90, 80, 85, 75, 88, 65, 92, 70, 85, 72],
    "city": ["Dhaka", "CTG", "Dhaka", "Sylhet", "Dhaka",
             "CTG", "Dhaka", "Rajshahi", "Dhaka", "CTG"]
}

df = pd.DataFrame(data)
df["average"] = (df["math"] + df["english"] + df["science"]) / 3
df["result"] = df["average"].apply(lambda x: "Pass" if x >= 75 else "Fail")

# ৬টা গ্রাফ একসাথে
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle("Student Complete Analysis", fontsize=16)

# গ্রাফ ১ — Bar
sns.barplot(x="name", y="average", data=df,
            palette="Blues_d", ax=axes[0, 0])
axes[0, 0].set_title("গড় নম্বর")
axes[0, 0].tick_params(axis="x", rotation=45)

# গ্রাফ ২ — Box
sns.boxplot(data=df[["math", "english", "science"]],
            palette="Set2", ax=axes[0, 1])
axes[0, 1].set_title("নম্বরের বিতরণ")

# গ্রাফ ৩ — Heatmap
corr = df[["math", "english", "science", "average"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm",
            fmt=".2f", ax=axes[0, 2])
axes[0, 2].set_title("বিষয়ের সম্পর্ক")

# গ্রাফ ৪ — Scatter
sns.scatterplot(x="math", y="english", hue="result",
                data=df, palette={"Pass": "green", "Fail": "red"},
                ax=axes[1, 0], s=100)
axes[1, 0].set_title("Math vs English")
axes[1, 0].grid(True)

# গ্রাফ ৫ — Count
sns.countplot(x="city", data=df,
              palette="Set1", ax=axes[1, 1])
axes[1, 1].set_title("শহর অনুযায়ী ছাত্র")

# গ্রাফ ৬ — Histogram
sns.histplot(df["average"], bins=8, kde=True,
             color="blue", ax=axes[1, 2])
axes[1, 2].set_title("গড় নম্বরের বিতরণ")
axes[1, 2].grid(True)

plt.tight_layout()
plt.show()

print(f"\nমোট ছাত্র: {len(df)}")
print(f"Pass: {len(df[df['result'] == 'Pass'])}")
print(f"Fail: {len(df[df['result'] == 'Fail'])}")
print(f"সেরা ছাত্র: {df.loc[df['average'].idxmax(), 'name']}")
print(f"সর্বোচ্চ গড়: {df['average'].max():.1f}")