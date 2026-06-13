import numpy as np

class MLP_FFN:
    """Rede Neural Feed Forward (Multilayer Perceptron) com uma camada oculta e Momentum."""
    def __init__(self, n_input: int, n_hidden: int, n_output: int, 
                 learning_rate: float = 0.1, epochs: int = 10000, 
                 alpha: float = 0.9, random_state: int = 1):
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.n_output = n_output
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.alpha = alpha

        rgen = np.random.RandomState(random_state)
        self.weights_h = rgen.normal(loc=0.0, scale=0.1, size=(n_input, n_hidden))
        self.bias_h = np.zeros(n_hidden)
        self.weights_o = rgen.normal(loc=0.0, scale=0.1, size=(n_hidden, n_output))
        self.bias_o = np.zeros(n_output)

        self.prev_update_wh = np.zeros_like(self.weights_h)
        self.prev_update_bh = np.zeros_like(self.bias_h)
        self.prev_update_wo = np.zeros_like(self.weights_o)
        self.prev_update_bo = np.zeros_like(self.bias_o)
        self.cost_ = []

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def _sigmoid_derivative(self, s: np.ndarray) -> np.ndarray:
        return s * (1.0 - s)

    def _forward(self, X: np.ndarray):
        net_hidden = np.dot(X, self.weights_h) + self.bias_h
        act_hidden = self._sigmoid(net_hidden)
        net_output = np.dot(act_hidden, self.weights_o) + self.bias_o
        act_output = self._sigmoid(net_output)
        return act_hidden, act_output

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'MLP_FFN':
        self.cost_ = []
        n_samples = X.shape[0]

        for epoch in range(self.epochs):
            act_hidden, act_output = self._forward(X)
            cost = np.sum((y - act_output)**2) / (2.0 * n_samples)
            self.cost_.append(cost)

            if cost < 0.001:
                break

            error_output = y - act_output
            delta_output = error_output * self._sigmoid_derivative(act_output)

            error_hidden = np.dot(delta_output, self.weights_o.T)
            delta_hidden = error_hidden * self._sigmoid_derivative(act_hidden)

            grad_weights_o = np.dot(act_hidden.T, delta_output) / n_samples
            grad_bias_o = np.sum(delta_output, axis=0) / n_samples
            grad_weights_h = np.dot(X.T, delta_hidden) / n_samples
            grad_bias_h = np.sum(delta_hidden, axis=0) / n_samples

            update_wo = (self.learning_rate * grad_weights_o) + (self.alpha * self.prev_update_wo)
            update_bo = (self.learning_rate * grad_bias_o) + (self.alpha * self.prev_update_bo)
            update_wh = (self.learning_rate * grad_weights_h) + (self.alpha * self.prev_update_wh)
            update_bh = (self.learning_rate * grad_bias_h) + (self.alpha * self.prev_update_bh)

            self.weights_o += update_wo
            self.bias_o += update_bo
            self.weights_h += update_wh
            self.bias_h += update_bh

            self.prev_update_wo = update_wo
            self.prev_update_bo = update_bo
            self.prev_update_wh = update_wh
            self.prev_update_bh = update_bh
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_proc = np.atleast_2d(X)
        _, act_output = self._forward(X_proc)
        return np.where(act_output > 0.5, 1, 0)