import pandas as pd
import numpy as np

print("=== Student Result Analyzer ===")

# ডেটা বানাও
data = {
    "name": ["Rahim", "Karim", "Jamal", "Ritu", "Salam"],
    "math": [80, 90, None, 70, 85],
    "english": [75, 85, 90, None, 80],
    "science": [90, 80, 85, 75, None]
}

df = pd.DataFrame(data)

print("\nOriginal Data:")
print(df)

print("\nMissing Data:")
print(df.isnull().sum())

# Missing data পূরণ করো গড় দিয়ে
df["math"] = df["math"].fillna(df["math"].mean())
df["english"] = df["english"].fillna(df["english"].mean())
df["science"] = df["science"].fillna(df["science"].mean())

print("\nMissing পূরণের পরে:")
print(df)

# মোট এবং গড় নম্বর যোগ করো
df["total"] = df["math"] + df["english"] + df["science"]
df["average"] = df["total"] / 3

print("\nফলাফল:")
print(df)

# সেরা ছাত্র
best = df[df["average"] == df["average"].max()]
print(f"\nসেরা ছাত্র: {best['name'].values[0]}")
print(f"গড় নম্বর: {best['average'].values[0]:.1f}")

# পাস ফেল
df["result"] = df["average"].apply(
    lambda x: "Pass" if x >= 70 else "Fail"
)

print("\nচূড়ান্ত ফলাফল:")
print(df[["name", "average", "result"]])

# CSV তে সেভ করো
df.to_csv("result.csv", index=False)
print("\nresult.csv সেভ হয়েছে!")