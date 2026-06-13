import numpy as np

class Perceptron:
    """Implementação do classificador Perceptron de Rosenblatt para separação linear."""
    def __init__(self, eta: float = 0.01, n_iter: int = 50, random_state: int = 1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state
        self.w_ = None
        self.errors_ = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'Perceptron':
        rgen = np.random.RandomState(self.random_state)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=1 + X.shape[1])
        self.errors_ = []

        for i in range(self.n_iter):
            errors = 0
            for xi, target in zip(X, y):
                update = self.eta * (target - self.predict(xi))
                self.w_[1:] += update * xi
                self.w_[0] += update
                errors += int(update != 0.0)
            
            self.errors_.append(errors)
            if errors == 0:
                break
        return self

    def net_input(self, X: np.ndarray) -> np.ndarray:
        X_proc = np.atleast_2d(X)
        return np.dot(X_proc, self.w_[1:]) + self.w_[0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.net_input(X) >= 0.0, 1, -1)