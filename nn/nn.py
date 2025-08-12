from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray

fp32 = np.float32


# ----------------------------------------------------------------------------
# Neural network layers
# ----------------------------------------------------------------------------
class Parameter:
    """Convinient wrapper for parameters and it's gradients"""

    def __init__(self, data: NDArray[fp32]) -> None:
        self.data = data
        self.grad = np.zeros_like(data)

    def zero_grad(self):
        self.grad.fill(0.0)

    def __repr__(self):
        return f"Parameter[shape={self.data.shape}]"


class Layer(ABC):
    """Abstract class for all neural net layers."""

    def __init__(self) -> None:
        self.x: Optional[NDArray[fp32]] = None
        self.y: Optional[NDArray[fp32]] = None
        self.params: Dict[str, Parameter] = dict()
        pass

    @abstractmethod
    def forward(self, x: NDArray[fp32]) -> NDArray[fp32]:
        pass

    @abstractmethod
    def backward(self, grad: NDArray[fp32]) -> NDArray[fp32]:
        pass

    def zero_grad(self):
        for param in self.parameters():
            param.zero_grad()

    def parameters(self):
        for param in self.params.values():
            yield param

    @abstractmethod
    def __repr__(self) -> str:
        pass


class Linear(Layer):
    """Linear layer"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: Generator,
    ) -> None:
        """
        Parameters:
            in_features (int): Dimention of input features.
            out_features (int): Dimention of output features.
            rng (np.random.Generator): RNG to initialise weights
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        weights = rng.standard_normal((in_features, out_features), dtype=fp32)
        weights *= 0.1
        bias = np.zeros((1, out_features), dtype=fp32)
        self.params = {
            "weights": Parameter(weights),
            "bias": Parameter(bias),
        }

    def forward(self, x: NDArray[fp32]) -> NDArray[fp32]:
        self.x = x
        y = x @ self.params["weights"].data
        y += self.params["bias"].data
        return y

    def backward(self, grad: NDArray[fp32]) -> NDArray[fp32]:
        assert self.x is not None
        self.params["bias"].grad += np.sum(grad, axis=0, keepdims=True)

        # (N, in_dim).T @ (N, out_dim)
        self.params["weights"].grad += self.x.T @ grad

        return grad @ self.params["weights"].data.T

    def __repr__(self) -> str:
        return (
            f"Linear(in_features={self.in_features}, out_features={self.out_features})"
        )


class Tanh(Layer):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: NDArray[fp32]) -> NDArray[fp32]:
        y = np.tanh(x, dtype=fp32)
        self.y = y
        return y

    def backward(self, grad: NDArray[fp32]) -> NDArray[fp32]:
        assert self.y is not None
        grad *= 1.0 - self.y * self.y
        return grad

    def __repr__(self) -> str:
        return "Tanh()"


# ----------------------------------------------------------------------------
# Wraper class for convinient use of neural network ops
# ----------------------------------------------------------------------------
class FeedForwardNN:
    def __init__(self, layers: List[Layer]) -> None:
        self.layers = layers

    def __call__(self, x: NDArray[fp32]) -> NDArray[fp32]:
        assert x.ndim > 1, "Need batch dim"
        h = x
        for layer in self.layers:
            h = layer.forward(h)
        return h

    def backward(self, grad: NDArray[fp32]):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

        # don't need the leaf node grad
        # del grad

    def parameters(self):
        for layer in self.layers:
            yield from layer.parameters()

    def zero_grad(self):
        for layer in self.layers:
            layer.zero_grad()

    def __repr__(self) -> str:
        repr = []
        for layer in self.layers:
            repr.append(str(layer))

        return "--\n--".join(repr)


# ----------------------------------------------------------------------------
# Loss functions
# ----------------------------------------------------------------------------
def mse_loss(
    input: NDArray[fp32],
    target: NDArray[fp32],
) -> Tuple[fp32, NDArray[fp32]]:
    assert input.shape == target.shape
    n, d = input.shape
    err: NDArray[fp32] = input - target
    mse: fp32 = np.mean(err * err)
    grad: NDArray = (2.0 / (n * d)) * err

    return mse, grad
