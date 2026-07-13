import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

print("Seaborn ready!")

data = {
    "name": ["Rahim", "Karim", "Jamal", "Ritu", "Salam",
             "Hasan", "Mitu", "Rakib", "Sonia", "Fahim"],
    "math": [80, 90, 75, 70, 85, 60, 95, 72, 88, 65],
    "english": [75, 85, 90, 80, 80, 70, 88, 78, 92, 68],
    "science": [90, 80, 85, 75, 88, 65, 92, 70, 85, 72],
    "age": [20, 22, 21, 20, 23, 21, 22, 20, 21, 22],
    "city": ["Dhaka", "CTG", "Dhaka", "Sylhet", "Dhaka",
             "CTG", "Dhaka", "Rajshahi", "Dhaka", "CTG"]
}

df = pd.DataFrame(data)
df["average"] = (df["math"] + df["english"] + df["science"]) / 3
df["result"] = df["average"].apply(lambda x: "Pass" if x >= 75 else "Fail")

print(df)


plt.figure(figsize=(10, 6))
sns.barplot(x="name", y="average", data=df, palette="Blues_d")
plt.title("ছাত্রদের গড় নম্বর")
plt.xlabel("নাম")
plt.ylabel("গড় নম্বর")
plt.xticks(rotation=45)
plt.grid(True)
plt.show()


#Box plot

plt.figure(figsize=(10, 6))
sns.boxplot(data=df[["math", "english", "science"]], palette="Set2")
plt.title("বিষয় অনুযায়ী নম্বরের বিতরণ")
plt.xlabel("বিষয়")
plt.ylabel("নম্বর")
plt.grid(True)
plt.show()


#Heatmap 

plt.figure(figsize=(8, 6))
correlation = df[["math", "english", "science", "average"]].corr()
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("বিষয়গুলোর মধ্যে সম্পর্ক")
plt.show()


#Scatter plot with color

plt.figure(figsize=(10, 6))
sns.scatterplot(x="math", y="english", 
                hue="result", 
                size="science",
                data=df, 
                palette={"Pass": "green", "Fail": "red"})
plt.title("Math vs English (Pass/Fail)")
plt.xlabel("Math নম্বর")
plt.ylabel("English নম্বর")
plt.grid(True)
plt.show()

#count plot

plt.figure(figsize=(8, 6))
sns.countplot(x="city", data=df, palette="Set1")
plt.title("কোন শহর থেকে কতজন ছাত্র")
plt.xlabel("শহর")
plt.ylabel("ছাত্র সংখ্যা")
plt.grid(True)
plt.show()

#Histogram with distribution 

plt.figure(figsize=(10, 6))
sns.histplot(df["average"], bins=10, kde=True, color="blue")
plt.title("গড় নম্বরের বিতরণ")
plt.xlabel("গড় নম্বর")
plt.ylabel("ছাত্র সংখ্যা")
plt.grid(True)
plt.show()