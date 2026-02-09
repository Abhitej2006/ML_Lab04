
import numpy as np
import matplotlib.pyplot as plt

X = np.random.randint(1, 11, (20, 2))
y = np.array([0 if x.sum() < 12 else 1 for x in X])

plt.scatter(X[y==0,0], X[y==0,1])
plt.scatter(X[y==1,0], X[y==1,1])
plt.savefig("outputs/synthetic_scatter.png", dpi=300)
plt.show()
