print("Hi! I am starting to learing python")
print("I will build LLM One day")
print(100)
print(3.14)

name ="Rahim"
age =25
height =5.8
is_student= True

print(name)
print(age)
print(height)
print(is_student)

a=10
b=3

print(a+b)
print(a-b)
print(a*b)
print(a/b)
print(a//b)
print(a%b)
print(a**b)

#startworking with string

First_name ="Rahim"
last_name ="khan"

full_name= First_name + " " + last_name
print(full_name)

#f-string -

age = 25

print(f"MY Name is {full_name}, I am {age} years old")

print(len(full_name))

print(full_name.upper())

print(full_name.lower())


name = input("What is your name")
print(f"Hlw, {name}!")

age= int(input("how old are you?"))
print(f"you are {age} years old")
print(f"After 10 Year you will be {age+10} years old")

ageg = int(input("Enter your ageg:"))

if ageg>=18:
    print("You are adult")
    print("you can apply vote")

elif ageg>=13:
    print("You are tanezer")

elif ageg>=5:
    print("You are childen")
else:
    print("You are small")


for i in range(1, 10):
    print(f"Number: {i}")
print("___")

#one list all item 

fruits =["mango", "banana", "lichi", "anaros"]
for fruits in fruits: 
    print(f"fruits: {fruits}")

print("___")

#range 
for i in range (1,11):
    print(f"5* {i} = {5*i}")

count =1

while count <+5:
    print (f"count: {count}")
    count = count +1 

print ("The End")


def greet(name):
    print(f"Hello, {name}! How are you ? ")

name = input("Enter your Name ")
greet(name)
greet("karim")

print("___")

def add(a,b):
    result = a+b
    return result

print(f"Result: {add(10,20)}")
print(f"Result: {add(100,200)}")

print("___")

def power(number , exp=2):
    return number ** exp

print(power(5))
print(power(3,3))


def add(a, b):
    return a + b

def subtract(a, b):
    return a - b

def multiply(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        return "Cannot divide by zero!"
    return a / b

print("=== Simple Calculator ===")

num1 = float(input("Enter first number: "))
num2 = float(input("Enter second number: "))

print(f"Add:      {add(num1, num2)}")
print(f"Subtract: {subtract(num1, num2)}")
print(f"Multiply: {multiply(num1, num2)}")
print(f"Divide:   {divide(num1, num2)}")