import numpy as np

class KMeansScratch:
    """Simple K-Means implementation using NumPy."""

    def __init__(self, k=3, max_iter=100, random_state=42):
        self.k = k
        self.max_iter = max_iter
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        indices = rng.choice(len(X), self.k, replace=False)
        self.centroids = X[indices].copy()

        for _ in range(self.max_iter):
            distances = np.linalg.norm(
                X[:, None, :] - self.centroids[None, :, :],
                axis=2
            )
            labels = np.argmin(distances, axis=1)

            new_centroids = np.array([
                X[labels == j].mean(axis=0)
                if np.any(labels == j) else self.centroids[j]
                for j in range(self.k)
            ])

            if np.allclose(self.centroids, new_centroids):
                break
            self.centroids = new_centroids

        self.labels_ = labels
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        distances = np.linalg.norm(
            X[:, None, :] - self.centroids[None, :, :],
            axis=2
        )
        return np.argmin(distances, axis=1)
