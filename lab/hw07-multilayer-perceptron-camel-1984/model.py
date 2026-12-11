import numpy as np


class Linear:

    def __init__(
        self,
        in_features: int,
        out_features: int,
        init: str = "he",
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        match init:
            case "zeros":
                self.W = np.zeros((in_features, out_features))
            case "normal":
                self.W = rng.normal(0, 1, size=(in_features, out_features))
            case "xavier":
                std = np.sqrt(2 / (in_features + out_features))
                self.W = rng.normal(0, std, size=(in_features, out_features))
            case "he":
                std = np.sqrt(2 / in_features)
                self.W = rng.normal(0, std, size=(in_features, out_features))
            case _:
                raise ValueError(f"Неизвестная инициализация: {init}")

        self.b = np.zeros((out_features,))
        self.X = None
        self.grad_W = None
        self.grad_b = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.X = X
        Z = X @ self.W + self.b
        return Z

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        self.grad_W = self.X.T @ grad_output
        self.grad_b = grad_output.sum(axis=0)
        grad_input = grad_output @ self.W.T
        return grad_input


class ReLU:
    def forward(self, X: np.ndarray) -> np.ndarray:
        self.X = X
        Z = np.maximum(0, X)
        return Z

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * (self.X > 0)


class Sigmoid:
    def forward(self, X: np.ndarray) -> np.ndarray:
        Z = 1 / (1 + np.exp(-X))
        self.output = Z
        return Z

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * self.output * (1 - self.output)


class BinaryCrossEntropy:


    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:

        self.y_pred = np.clip(y_pred.astype(float), 1e-12, 1 - 1e-12)
        self.y_true = y_true
        loss = -(self.y_true * np.log(self.y_pred)
                 + (1 - self.y_true) * np.log(1 - self.y_pred))
        return float(np.mean(loss))

    def backward(self) -> np.ndarray:
        return (-self.y_true / self.y_pred
                + (1 - self.y_true) / (1 - self.y_pred)) / len(self.y_pred)


class SGD:

    def __init__(self, layers: list[Linear], learning_rate: float):
        self.layers = layers
        self.learning_rate = learning_rate

    def step(self) -> None:
        for layer in self.layers:
            layer.W -= self.learning_rate * layer.grad_W
            layer.b -= self.learning_rate * layer.grad_b
