import numpy as np
import matplotlib.pyplot as plt

def plot_function_and_derivative(f, derivative, x):
    y = f(x)
    dy = derivative(x)

    plt.figure(figsize=(9, 5))
    plt.plot(x, y, label="f(x)")
    plt.plot(x, dy, label="f'(x)")
    plt.xlabel("x")
    plt.ylabel("value")
    plt.title("Function and Derivative")
    plt.grid(True)
    plt.legend()
    plt.show()
