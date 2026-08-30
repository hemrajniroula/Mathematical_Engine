import numpy as np
import matplotlib.pyplot as plt
from mathematics.calculus import numerical_derivative

f = lambda x: x**3 - 2*x**2 + x

x = np.linspace(-3, 3, 500)
dy = numerical_derivative(f, x)

plt.plot(x, f(x), label="f(x)")
plt.plot(x, dy, label="Numerical derivative")
plt.title("Numerical Differentiation with NumPy")
plt.xlabel("x")
plt.ylabel("value")
plt.grid(True)
plt.legend()
plt.show()
