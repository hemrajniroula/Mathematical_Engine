import numpy as np

def vector_magnitude(v):
    return np.linalg.norm(v)

def dot_product(a, b):
    return np.dot(a, b)

def cross_product(a, b):
    return np.cross(a, b)

def matrix_multiply(A, B):
    return np.asarray(A) @ np.asarray(B)

def eigen_decomposition(A):
    return np.linalg.eig(np.asarray(A))

def covariance_matrix(X):
    X = np.asarray(X, dtype=float)
    return np.cov(X, rowvar=False)
