#!python
from time import time

import numpy as np

from nn import FeedForwardNN, Linear, ReLU, Tanh, mse_loss

rng = np.random.default_rng(seed=1337)

x = rng.standard_normal((128, 16), dtype=np.float32)
y = rng.standard_normal((128, 16), dtype=np.float32)

layers = [
    Linear(16, 128, rng),
    Tanh(),
]
for _ in range(128):
    layers.append(Linear(128, 128, rng))
    layers.append(Tanh())

layers.append(Linear(128, 16, rng))

model = FeedForwardNN(layers)

# print(model)

max_step: int = 100000
lr = 0.01
losses = []
for step in range(max_step):
    tic = time()
    model.zero_grad()  # sets grad to zero
    y_hat = model(x)  # forward pass

    loss, grad = mse_loss(y_hat, y)  # loss function
    losses.append(loss)
    model.backward(grad)  # populates the gradients

    # Gradient decent
    for param in model.parameters():
        param.data -= lr * param.grad
    toc = time()
    if step % 2500 == 0 or step == max_step - 1:
        print(
            f"Step: {step+1:^{len(str(max_step))}}/{max_step} | "
            f"Loss: {loss:^8.4f} | "
            f"Throughput: {0.001/(toc-tic) :^8.5f} step/ms"
        )
