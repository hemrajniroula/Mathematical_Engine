import numpy as np

def gaussian_pdf(x, mean=0.0, std=1.0):
    x = np.asarray(x, dtype=float)
    coefficient = 1 / (std * np.sqrt(2 * np.pi))
    exponent = np.exp(-0.5 * ((x - mean) / std) ** 2)
    return coefficient * exponent

def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 1 / (1 + np.exp(-x))
