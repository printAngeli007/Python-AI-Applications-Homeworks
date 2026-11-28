import numpy as np
import matplotlib.pyplot as plt

# Завдання 1: f(x) = x^2 * sin(x), x in [-10, 10]
x = np.linspace(-10, 10, 500)
y = x**2 * np.sin(x)
plt.figure(figsize=(8, 5))
plt.plot(x, y, color="royalblue", label=r"$f(x)=x^2\sin(x)$")
plt.title("Task 1: Function graph")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(True)
plt.legend()

# Завдання 2: нормальний розподіл (mean=5, sigma=2), 1000 чисел
normal_data = np.random.normal(loc=5, scale=2, size=1000)
plt.figure(figsize=(8, 5))
plt.hist(normal_data, bins=30, color="skyblue", edgecolor="black")
plt.title("Task 2: Normal distribution histogram")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.grid(axis="y", alpha=0.3)

# Завдання 3: кругова діаграма хобі
hobbies = ["Art", "Python", "Piano", "Baking", "Walking"]
shares = [25, 25, 15, 20, 15]
plt.figure(figsize=(7, 7))
plt.pie(shares, labels=hobbies, autopct="%1.1f%%", startangle=90)
plt.title("Task 3: My hobbies")

# Завдання 4: box-plot для маси 100 фруктів кожного виду
np.random.seed(42)
apples = np.random.normal(180, 20, 100)
bananas = np.random.normal(120, 15, 100)
oranges = np.random.normal(150, 18, 100)
pears = np.random.normal(170, 22, 100)
fruit_data = [apples, bananas, oranges, pears]
plt.figure(figsize=(8, 5))
plt.boxplot(fruit_data, labels=["Apples", "Bananas", "Oranges", "Pears"])
plt.title("Task 4: Fruit mass (100 fruits each)")
plt.xlabel("Fruit type")
plt.ylabel("Mass (g)")
plt.grid(axis="y", alpha=0.3)

# Завдання 5: 100 рівномірно розподілених точок [0, 1]
x_random = np.random.uniform(0, 1, 100)
y_random = np.random.uniform(0, 1, 100)
plt.figure(figsize=(8, 5))
plt.scatter(x_random, y_random, color="green", alpha=0.6)
plt.title("Task 5: Random scatter plot")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True, alpha=0.3)

# Завдання 6: sin(x), cos(x), sin(x)+cos(x)
x_func = np.linspace(-2 * np.pi, 2 * np.pi, 500)
plt.figure(figsize=(9, 5))
plt.plot(x_func, np.sin(x_func), color="red", label="f(x) = sin(x)")
plt.plot(x_func, np.cos(x_func), color="blue", label="g(x) = cos(x)")
plt.plot(x_func, np.sin(x_func) + np.cos(x_func), color="green", label="h(x) = sin(x) + cos(x)")
plt.title("Task 6: Trigonometric functions")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
