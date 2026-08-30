import numpy as np

def euler_method(f, y0, t):
    """Solve dy/dt=f(t,y) with the Euler method."""
    t = np.asarray(t, dtype=float)
    y = np.zeros_like(t)
    y[0] = y0
    for i in range(len(t) - 1):
        h = t[i + 1] - t[i]
        y[i + 1] = y[i] + h * f(t[i], y[i])
    return y
