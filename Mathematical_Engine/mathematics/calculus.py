import numpy as np

def numerical_derivative(f, x, h=1e-5):
    """Central-difference approximation of the first derivative."""
    return (f(x + h) - f(x - h)) / (2 * h)

def partial_derivative(f, x, axis=0, h=1e-5):
    """Numerical partial derivative of a multivariable function."""
    x = np.asarray(x, dtype=float)
    xp = x.copy()
    xm = x.copy()
    xp[axis] += h
    xm[axis] -= h
    return (f(xp) - f(xm)) / (2 * h)

def numerical_gradient(f, x, h=1e-5):
    """Numerical gradient using central differences."""
    x = np.asarray(x, dtype=float)
    return np.array([
        partial_derivative(f, x, axis=i, h=h)
        for i in range(len(x))
    ])

def numerical_integral(x, y):
    """Numerical integral using the trapezoidal rule."""
    return np.trapezoid(y, x)
