import numpy as np 
print("Numpy Ready!")
#General list of python
normal_list = [1,2,3,4,5]
#Numpy Array

my_array =np.array([1,2,3,4,5])

print ("Normal List:" , normal_list)

print ("Numpy Array: ", my_array)
print ("Type:" , type(my_array))

#list dia gun kore loop lage 

result=[]

for num in normal_list:
    result.append(num *2)

print ("List : " , result)

#Numpy dia ek line 
result =my_array*2
print("Numpy Dia", result)

#All Zoros
zeros =np.zeros(5)
print ("ZEros:", zeros)

#All one ones
ones =np.ones(5)
print("ones:", ones)

#0 to 10 projonto 2 gap

r=np.arange(0,10,2)
print("Range", r)

#0 to 1 er modde 5 ta similar durutto

l=np.linspace(0,1,5)
print("linespace:", 1)

#5 ramdom number
random=np.random.rand(5)
print("Random", random)

#Array er Detail jana

a=np.array([10 , 20,30,40,50])

print("Array:", a)
print("Shape:", a.shape)
print("Size:", a.size)
print("Dtype", a.dtype)
print("Dimension:", a.ndim)

#one element neo

print(a[0])
print(a[1])
print(a[-1])
print(a[-2])

print("___")

#multipul element raka 

print(a[0:3])
print(a[2:])
print(a[:3])
print(a[::2])

#Math of Array 

x=np.array([1,2,3,4,5])
y=np.array([10,20,30,40,50])

print("Addition", x+y)
print("substraction:", y-x)
print ("multiple", x*y)
print("Division:", y/x)

print("___")

print("Sum:", np.sum(y))
print("mean", np.mean(y))
print("max", np.max(y))
print("Min:", np.min(y))
print("std:", np.std(a))
print("Sqrt:", np.sqrt(a))

print("___")

print("Sort", np.sort(x))
print("Argmax", np.argmax(y))
# ৩ সারি ৩ কলামের matrix
matrix = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
])

print("Matrix:")
print(matrix)
print("Shape:", matrix.shape)   # (3, 3)
print("Size:", matrix.size)     # 9

print("---")

# নির্দিষ্ট element নেওয়া
print("সারি ০, কলাম ০:", matrix[0, 0])  # 1
print("সারি ১, কলাম ২:", matrix[1, 2])  # 6
print("সারি ২, কলাম ১:", matrix[2, 1])  # 8

print("---")

# পুরো সারি বা কলাম নেওয়া
print("প্রথম সারি:", matrix[0])         # [1 2 3]
print("দ্বিতীয় সারি:", matrix[1])      # [4 5 6]
print("প্রথম কলাম:", matrix[:, 0])      # [1 4 7]
print("দ্বিতীয় কলাম:", matrix[:, 1])   # [2 5 8]

a = np.array([
    [1, 2],
    [3, 4]
])

b = np.array([
    [5, 6],
    [7, 8]
])

print("যোগ:")
print(a + b)

print("গুণ (element wise):")
print(a * b)

print("Matrix Multiply:")
print(np.dot(a, b))

print("Transpose:")
print(a.T)
