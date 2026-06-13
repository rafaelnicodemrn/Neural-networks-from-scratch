import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from models.perceptron import Perceptron
from models.mlp import MLP_FFN

def plot_decision_boundary(model, X, y, title):
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02), np.arange(y_min, y_max, 0.02))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    if Z.ndim > 1:
        Z = Z.ravel()
    Z = Z.reshape(xx.shape)
    
    plt.figure(figsize=(10, 6))
    plt.contourf(xx, yy, Z, alpha=0.4, cmap='RdYlBu')
    plt.scatter(X[:, 0], X[:, 1], c=y, s=30, edgecolor='k', cmap='RdYlBu')
    plt.title(title)
    plt.grid(True)

# Geração de dados
X, y = make_moons(n_samples=200, noise=0.1, random_state=42)

# Treinamento e Plot - Perceptron
ppn = Perceptron(eta=0.01, n_iter=100).fit(X, np.where(y == 0, -1, 1))
plot_decision_boundary(ppn, X, y, "Perceptron - Limitação Linear")

# Treinamento e Plot - MLP
mlp = MLP_FFN(n_input=2, n_hidden=4, n_output=1, epochs=5000, learning_rate=0.1, alpha=0.9).fit(X, y.reshape(-1, 1))
plot_decision_boundary(mlp, X, y, "MLP / FFN - Fronteira Não-Linear")

plt.show()