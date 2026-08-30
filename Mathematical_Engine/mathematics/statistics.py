import numpy as np

def mean(x):
    return np.mean(x)

def variance(x, ddof=0):
    return np.var(x, ddof=ddof)

def standard_deviation(x, ddof=0):
    return np.std(x, ddof=ddof)

def covariance(x, y):
    return np.cov(x, y)[0, 1]

def correlation(x, y):
    return np.corrcoef(x, y)[0, 1]
