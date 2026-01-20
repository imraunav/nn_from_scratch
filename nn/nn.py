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
        weights *= (
            1 * (2 / (in_features + out_features)) ** 0.5
        )  # Xavier normal initialise
        bias = np.zeros((1, out_features), dtype=fp32)
        self.params = {
            "weights": Parameter(weights),
            "bias": Parameter(bias),
        }

    def forward(self, x: NDArray[fp32]) -> NDArray[fp32]:
        self.x = x

        # (N, in_dim) @ (in_dim, out_dim) -> (N, out_dim)
        y = x @ self.params["weights"].data

        # (N, out_dim) + (1, out_dim) -> (N, out_dim)
        y += self.params["bias"].data
        return y

    def backward(self, grad: NDArray[fp32]) -> NDArray[fp32]:
        assert self.x is not None

        # (N, out_dim) -> (1, out_dim)
        self.params["bias"].grad += np.sum(grad, axis=0, keepdims=True)

        # (N, in_dim).T @ (N, out_dim) -> (in_dim, out_dim)
        self.params["weights"].grad += self.x.T @ grad

        # (N, out_dim) @ (in_dim, out_dim).T -> (N, in_dim)
        return grad @ self.params["weights"].data.T

    def __repr__(self) -> str:
        return (
            f"Linear(in_features={self.in_features}, out_features={self.out_features})"
        )


class Tanh(Layer):
    """Tanh activation function"""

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


class ReLU(Layer):
    """ReLU activation function"""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: NDArray[fp32]) -> NDArray[fp32]:
        y = np.maximum(0.0, x, dtype=fp32)
        self.y = y
        return y

    def backward(self, grad: NDArray[fp32]) -> NDArray[fp32]:
        assert self.y is not None
        grad *= (self.y > 0).astype(fp32)
        return grad

    def __repr__(self) -> str:
        return "ReLU()"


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

        return "FFNN:\n" + "\t" + "\n\t".join(repr) + "\n"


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


# def softmax(logits: NDArray[fp32]) -> NDArray[fp32]:
#     max_scores = np.max(logits, axis=-1, keepdims=True)  # stabilisation
#     counts = np.exp(logits - max_scores, dtype=fp32)
#     probs = counts / np.sum(counts, axis=-1, keepdims=True, dtype=fp32)
#     return probs


def cross_entropy_loss(
    logits: NDArray[fp32],
    targets: NDArray[np.int64],
) -> Tuple[fp32, NDArray[fp32]]:
    n, _ = logits.shape
    assert n == targets.shape[0] and targets.ndim == 1

    # softmax
    max_idx = np.argmax(logits, axis=-1)
    logit_maxes = np.max(logits, axis=-1, keepdims=True)
    # stabilisation
    # should give 0.0 grad for dL/dlogit_maxes but numerical values very small
    norm_logits = logits - logit_maxes
    counts = np.exp(norm_logits, dtype=fp32)
    counts_sum = np.sum(counts, axis=-1, keepdims=True, dtype=fp32)
    counts_sum_inv = counts_sum**-1
    probs = counts * counts_sum_inv

    # logprobs
    logprobs = np.log(probs)
    loss = -logprobs[range(n), targets].mean()

    # grads (Karpathy)
    # dlogprobs = np.zeros_like(probs)
    # dlogprobs[range(n), targets] = -1.0 / n
    # dprobs = (1.0 / probs) * dlogprobs
    # dcounts_sum_inv = (counts * dprobs).sum(axis=-1, keepdims=True)
    # dcounts = counts_sum_inv * dprobs
    # dcounts_sum = (-(counts_sum**-2)) * dcounts_sum_inv
    # dcounts += np.ones_like(counts) * dcounts_sum
    # dnorm_logits = counts * dcounts
    # dlogits = dnorm_logits.copy()
    # dlogit_maxes = (-dnorm_logits).sum(axis=-1, keepdims=True)
    # dlogit_branch2 = np.zeros_like(dlogits)
    # dlogit_branch2[range(n), max_idx] = 1.0
    # dlogit_branch2 *= dlogit_maxes
    # dlogits += dlogit_branch2

    # grads (gpt)
    # dlogits2 = probs.copy()
    # dlogits2[range(n), targets] -= 1.0
    # dlogits2 /= n
    # print(np.all(dlogits == dlogits2), np.allclose(dlogits, dlogits2))
    # dlogits = probs.copy()
    # dlogits[range(n), targets] -= 1.0
    # dlogits /= n

    grad = probs.copy()
    grad[range(n), targets] -= 1.0
    grad /= n
    return loss, grad


# def cross_entropy_loss(
#     logits: NDArray[fp32], target: NDArray[np.int64]
# ) -> Tuple[fp32, NDArray[fp32]]:
#     n, _ = logits.shape
#     assert target.shape[0] == n and target.ndim == 1
#
#     max_logits = np.max(logits, axis=1, keepdims=True)  # (n, 1)
#     exp = np.exp(logits - max_logits)
#     log_sum_exp = max_logits + np.log(np.sum(exp, axis=1, keepdims=True))  # (n, 1)
#     correct_logits = logits[np.arange(n), target][..., None]  # (n, 1)
#     ce = np.mean(log_sum_exp - correct_logits, dtype=fp32)  # float32
#
#     prob = exp / np.sum(exp, axis=1, keepdims=True, dtype=fp32)
#     grad = prob
#     grad[np.arange(n), target] -= 1.0
#     grad /= n
#     return ce, grad
