import matplotlib.pyplot as plt

print("Matplotlib ready!")

import matplotlib.pyplot as plt

# ডেটা
x = [1, 2, 3, 4, 5]
y = [10, 20, 30, 40, 50]

# গ্রাফ বানাও
plt.plot(x, y)
plt.title("আমার প্রথম গ্রাফ")
plt.xlabel("X অক্ষ")
plt.ylabel("Y অক্ষ")
plt.show()




# ML মডেলের training এর মতো
# প্রতিটা step এ error কমছে
steps = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
error = [90, 75, 60, 50, 40, 35, 28, 20, 15, 10]

plt.plot(steps, error, color="red", marker="o")
plt.title("Model Training — Error কমছে")
plt.xlabel("Training Step")
plt.ylabel("Error")
plt.grid(True)
plt.show()



# কোন শহরে কতজন মানুষ
cities = ["Dhaka", "Chittagong", "Sylhet", "Rajshahi"]
population = [150, 80, 50, 60]

plt.bar(cities, population, color=["blue", "green", "red", "orange"])
plt.title("শহর অনুযায়ী জনসংখ্যা")
plt.xlabel("শহর")
plt.ylabel("জনসংখ্যা (লাখ)")
plt.grid(True)
plt.show()






# বাড়ির আকার vs দাম
size = [500, 800, 1000, 1200, 1500, 1800, 2000, 2500]
price = [20, 30, 45, 55, 65, 80, 90, 120]

plt.scatter(size, price, color="blue", marker="o", s=100)
plt.title("বাড়ির আকার vs দাম")
plt.xlabel("বাড়ির আকার (sqft)")
plt.ylabel("দাম (লাখ)")
plt.grid(True)
plt.show()


import numpy as np

# ১০০ জন ছাত্রের নম্বর
marks = np.random.randint(40, 100, 100)

plt.hist(marks, bins=10, color="green", edgecolor="black")
plt.title("১০০ জন ছাত্রের নম্বর বিতরণ")
plt.xlabel("নম্বর")
plt.ylabel("কতজন ছাত্র")
plt.grid(True)
plt.show()

# পাস ফেল এর হিসাব
results = [75, 25]
labels = ["Pass", "Fail"]
colors = ["green", "red"]
explode = (0.1, 0)

plt.pie(results, labels=labels, colors=colors,
        explode=explode, autopct="%1.1f%%")
plt.title("ছাত্রদের পাস ফেল")
plt.show()


import matplotlib.pyplot as plt
import numpy as np

# ৪টা গ্রাফ একসাথে
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

# গ্রাফ ১ — Line
steps = [1, 2, 3, 4, 5]
error = [90, 70, 50, 30, 10]
axes[0, 0].plot(steps, error, color="red", marker="o")
axes[0, 0].set_title("Model Training")
axes[0, 0].grid(True)

# গ্রাফ ২ — Bar
cities = ["Dhaka", "CTG", "Sylhet"]
population = [150, 80, 50]
axes[0, 1].bar(cities, population, color="blue")
axes[0, 1].set_title("জনসংখ্যা")
axes[0, 1].grid(True)

# গ্রাফ ৩ — Scatter
size = [500, 1000, 1500, 2000]
price = [20, 45, 65, 90]
axes[1, 0].scatter(size, price, color="green", s=100)
axes[1, 0].set_title("বাড়ির দাম")
axes[1, 0].grid(True)

# গ্রাফ ৪ — Histogram
marks = np.random.randint(40, 100, 100)
axes[1, 1].hist(marks, bins=10, color="orange", edgecolor="black")
axes[1, 1].set_title("নম্বর বিতরণ")
axes[1, 1].grid(True)

plt.tight_layout()
plt.show()