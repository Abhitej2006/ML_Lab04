
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

X = np.random.randint(1, 11, (20, 2))
y = np.array([0 if p.sum() < 12 else 1 for p in X])

for k in [1,3,5]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X, y)

    xx, yy = np.meshgrid(np.arange(0,10,0.1), np.arange(0,10,0.1))
    grid = np.c_[xx.ravel(), yy.ravel()]
    pred = model.predict(grid)

    plt.scatter(grid[:,0], grid[:,1], c=pred, alpha=0.2)
    plt.scatter(X[:,0], X[:,1], c=y)
    plt.title(f"k = {k}")
    plt.savefig(f"outputs/knn_k{k}.png", dpi=300)
    plt.show()
