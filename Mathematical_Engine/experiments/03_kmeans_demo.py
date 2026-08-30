import numpy as np
import matplotlib.pyplot as plt
from ml.kmeans import KMeansScratch

rng = np.random.default_rng(42)
X = np.vstack([
    rng.normal([2, 2], 0.5, (80, 2)),
    rng.normal([7, 3], 0.6, (80, 2)),
    rng.normal([4, 8], 0.5, (80, 2)),
])

model = KMeansScratch(k=3)
model.fit(X)

plt.scatter(X[:, 0], X[:, 1], c=model.labels_)
plt.scatter(
    model.centroids[:, 0],
    model.centroids[:, 1],
    marker="X",
    s=180
)
plt.title("K-Means From Scratch")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)
plt.show()
