import numpy as np
import matplotlib.pyplot as plt
from ml.linear_regression import LinearRegressionScratch

rng = np.random.default_rng(42)
X = np.linspace(0, 10, 100).reshape(-1, 1)
y = 3 * X[:, 0] + 5 + rng.normal(0, 2, len(X))

model = LinearRegressionScratch(learning_rate=0.01, epochs=2000)
model.fit(X, y)
pred = model.predict(X)

print("Weight:", model.weights)
print("Bias:", model.bias)

plt.scatter(X[:, 0], y, label="Data")
plt.plot(X[:, 0], pred, label="NumPy model")
plt.xlabel("X")
plt.ylabel("y")
plt.title("Linear Regression From Scratch")
plt.grid(True)
plt.legend()
plt.show()
