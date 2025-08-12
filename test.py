from time import time

import numpy as np

from nn import FeedForwardNN, Linear, Tanh, mse_loss

rng = np.random.default_rng(seed=1337)

x = rng.standard_normal((128, 16), dtype=np.float32)
y = rng.standard_normal((128, 16), dtype=np.float32)
model = FeedForwardNN(
    [
        Linear(16, 256, rng),
        Tanh(),
        Linear(256, 256, rng),
        Tanh(),
        Linear(256, 256, rng),
        Tanh(),
        Linear(256, 256, rng),
        Tanh(),
        Linear(256, 16, rng),
    ]
)

print(model)


max_step: int = 10000
lr = 0.001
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
    if step % 100 == 0 or step == max_step - 1:
        print(
            f"Step: {step+1:^{len(str(max_step))}}/{max_step} | "
            f"Loss: {loss:^8.4f} | "
            f"Throughput: {0.001/(toc-tic) :^8.5f} step/ms"
        )
