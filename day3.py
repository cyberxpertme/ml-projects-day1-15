import pandas as pd
print ("Pandas Ready!")


#Make Date Frame
data ={
    "name" : ["Rahim" , "Karim" , "Jamal" , "Ritu"],
    "age": [25,30,33,24],
    "city": ["Dhaka", "Chittagong", "Dhaka", "Sylhet"],
    "salary":[5000, 6000, 45000,55000]
}

df= pd.DataFrame(data)
print(df)


#information of Dataframe 

print("First 2 row")
print(df.head(2))

print("\nlast 2 row")

print(df.tail(2))

print("\nDataFrame Size")
print(df.shape)

print("\ncolume name")
print(df.columns)

print("\nall infor ")
print(df.info())

#specif colume

print("only name")
print(df["name"])

print("\n only age")
print(df["age"])

print("\n name and city ")
print(df[["name" , "city"]])

#specific colume

print(df.iloc[0])

print(df.iloc[1])

#ager avobe 25

print("age 25 avobe")
print(df[df["age"] >25])

#only Dhaka city er lok

print(df[(df["city"] == "Dhaka")])

print(df[(df["city"] == "Dhaka") & (df["age"] > 25) ] )

# আগের কোড রাখো, নিচে যোগ করো

print("সংখ্যার summary:")
print(df.describe())

print("\nগড় বয়স:")
print(df["age"].mean())

print("\nসর্বোচ্চ বেতন:")
print(df["salary"].max())

print("\nসর্বনিম্ন বেতন:")
print(df["salary"].min())

print("\nমোট বেতন:")
print(df["salary"].sum())

print("\nকোন শহরে কতজন:")
print(df["city"].value_counts())



import numpy as np

# Missing data সহ DataFrame
data = {
    "name": ["Rahim", "Karim", "Jamal", "Ritu", "Salam"],
    "age": [25, 30, None, 28, 22],
    "city": ["Dhaka", None, "Dhaka", "Sylhet", None],
    "salary": [50000, 60000, 45000, None, 55000]
}

df = pd.DataFrame(data)

print("Original Data:")
print(df)

print("\nকোথায় missing আছে:")
print(df.isnull())

print("\nকতটা missing আছে:")
print(df.isnull().sum())

print("\nMissing সারি বাদ দাও:")
print(df.dropna())

print("\nMissing এ গড় দিয়ে পূরণ করো:")
df["age"] = df["age"].fillna(df["age"].mean())
df["salary"] = df["salary"].fillna(df["salary"].mean())
print(df)
# CSV ফাইল পড়া
df = pd.read_csv("students.csv")

print("CSV থেকে পড়া ডেটা:")
print(df)

print("\nShape:", df.shape)
print("\nInfo:")
print(df.info())

# CSV ফাইলে সেভ করা
df["bonus"] = df["salary"] * 0.1
df.to_csv("students_updated.csv", index=False)
print("\nনতুন ফাইল সেভ হয়েছে!")
