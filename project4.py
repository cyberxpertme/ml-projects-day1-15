import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

print("=== Student Result Visualizer ===")

# ডেটা বানাও
data = {
    "name": ["Rahim", "Karim", "Jamal", "Ritu", "Salam"],
    "math": [80, 90, 75, 70, 85],
    "english": [75, 85, 90, 80, 80],
    "science": [90, 80, 85, 75, 88]
}

df = pd.DataFrame(data)
df["average"] = (df["math"] + df["english"] + df["science"]) / 3

# ৪টা গ্রাফ একসাথে
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("Student Result Analysis", fontsize=16)

# গ্রাফ ১ — কার গড় কত (Bar)
axes[0, 0].bar(df["name"], df["average"], color="blue")
axes[0, 0].set_title("ছাত্রদের গড় নম্বর")
axes[0, 0].set_xlabel("নাম")
axes[0, 0].set_ylabel("গড় নম্বর")
axes[0, 0].grid(True)

# গ্রাফ ২ — Math vs English (Scatter)
axes[0, 1].scatter(df["math"], df["english"], color="green", s=200)
for i, name in enumerate(df["name"]):
    axes[0, 1].annotate(name, (df["math"][i], df["english"][i]))
axes[0, 1].set_title("Math vs English")
axes[0, 1].set_xlabel("Math")
axes[0, 1].set_ylabel("English")
axes[0, 1].grid(True)

# গ্রাফ ৩ — বিষয় অনুযায়ী গড় (Bar)
subjects = ["Math", "English", "Science"]
averages = [df["math"].mean(), df["english"].mean(), df["science"].mean()]
axes[1, 0].bar(subjects, averages, color=["red", "blue", "green"])
axes[1, 0].set_title("বিষয় অনুযায়ী গড়")
axes[1, 0].set_xlabel("বিষয়")
axes[1, 0].set_ylabel("গড় নম্বর")
axes[1, 0].grid(True)

# গ্রাফ ৪ — পাস ফেল (Pie)
pass_count = len(df[df["average"] >= 75])
fail_count = len(df[df["average"] < 75])
axes[1, 1].pie(
    [pass_count, fail_count],
    labels=["Pass", "Fail"],
    colors=["green", "red"],
    autopct="%1.1f%%",
    explode=(0.1, 0)
)
axes[1, 1].set_title("পাস ফেল")

plt.tight_layout()
plt.show()

print("\nসেরা ছাত্র:", df.loc[df["average"].idxmax(), "name"])
print(f"সর্বোচ্চ গড়: {df['average'].max():.1f}")