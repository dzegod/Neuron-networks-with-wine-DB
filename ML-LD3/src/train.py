import numpy as np
from src.model import one_hot


def cross_entropy_loss(Y_pred, Y_true_onehot):
    m = Y_true_onehot.shape[0]
    loss = -np.sum(Y_true_onehot * np.log(Y_pred + 1e-9)) / m
    return loss


def train(model, X_train, y_train, epochs=1000, lr=0.01, print_every=200):
    n_classes     = len(np.unique(y_train))
    y_train_onehot = one_hot(y_train, n_classes)

    loses = []

    print(f"\n[train] Pradedamas mokymas: {epochs} epochų, lr={lr}")
    print(f"        {'Epocha':>8}  {'Nuostoliai':>12}")
    print(f"        {'-'*8}  {'-'*12}")

    for epoch in range(epochs):
        A3, cache = model.forward(X_train)

        loss = cross_entropy_loss(A3, y_train_onehot)
        loses.append(loss)

        grads = model.backward(A3, y_train_onehot, cache)
        model.update(grads, lr)

        if (epoch + 1) % print_every == 0:
            print(f"        {epoch+1:>8}  {loss:>12.4f}")

    print(f"\n[train] Baigta. Galutiniai nuostoliai: {loses[-1]:.4f}")
    return loses