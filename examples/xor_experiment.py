import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from models.perceptron import Perceptron
from models.mlp import MLP_FFN

# Setup de dados (XOR)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_p = np.array([-1, 1, 1, -1])  # Target Perceptron
y_m = np.array([[0], [1], [1], [0]])  # Target MLP

print("=== Executando Perceptron no XOR ===")
ppn = Perceptron(eta=0.1, n_iter=20)
ppn.fit(X, y_p)
print(f"Predições: {ppn.predict(X)} | Erros por época: {ppn.errors_}\n")

print("=== Executando MLP no XOR ===")
mlp = MLP_FFN(n_input=2, n_hidden=4, n_output=1, epochs=5000, learning_rate=0.5, alpha=0.9)
mlp.fit(X, y_m)
print(f"Predições:\n{mlp.predict(X)}")