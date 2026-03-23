import numpy as np

def tanh(x):
    return np.tanh(x)

def tanh_deriv(x):
    return 1.0 - np.tanh(x) ** 2

def softmax(x):
    shifted = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


class NeuralNetwork:
    def __init__(self, n_input, n_output, hidden1=3, hidden2=4):
        self.params = {
            'W1': np.random.randn(n_input,  hidden1) * np.sqrt(2.0 / n_input),
            'b1': np.zeros((1, hidden1)),
            'W2': np.random.randn(hidden1,  hidden2) * np.sqrt(2.0 / hidden1),
            'b2': np.zeros((1, hidden2)),
            'W3': np.random.randn(hidden2, n_output) * np.sqrt(2.0 / hidden2),
            'b3': np.zeros((1, n_output)),
        }
        print(f"[model] Sukurtas tinklas: {n_input}→{hidden1}→{hidden2}→{n_output}")

    def forward(self, X):
        p = self.params

        Z1 = X  @ p['W1'] + p['b1']
        A1 = tanh(Z1)

        Z2 = A1 @ p['W2'] + p['b2']
        A2 = tanh(Z2)

        Z3 = A2 @ p['W3'] + p['b3']
        A3 = softmax(Z3)

        cache = {'X': X, 'Z1': Z1, 'Z2': Z2, 'Z3': Z3, 'A1': A1, 'A2': A2}
        return A3, cache

    def backward(self, A3, Y_onehot, cache):
        p = self.params
        m = cache['X'].shape[0]

        dZ3 = A3 - Y_onehot
        dW3 = cache['A2'].T @ dZ3 / m
        db3 = dZ3.mean(axis=0, keepdims=True)

        dA2 = dZ3 @ p['W3'].T
        dZ2 = dA2 * tanh_deriv(cache['Z2'])
        dW2 = cache['A1'].T @ dZ2 / m
        db2 = dZ2.mean(axis=0, keepdims=True)

        dA1 = dZ2 @ p['W2'].T
        dZ1 = dA1 * tanh_deriv(cache['Z1'])
        dW1 = cache['X'].T  @ dZ1 / m
        db1 = dZ1.mean(axis=0, keepdims=True)

        grads = {
            'dW1': dW1, 'db1': db1,
            'dW2': dW2, 'db2': db2,
            'dW3': dW3, 'db3': db3,
        }
        return grads

    def update(self, grads, lr):
        for key in ['W1', 'b1', 'W2', 'b2', 'W3', 'b3']:
            self.params[key] -= lr * grads['d' + key]

    def predict(self, X):
        probabilities, _ = self.forward(X)
        return np.argmax(probabilities, axis=1)


def one_hot(y, n_classes):
    m = len(y)
    Y = np.zeros((m, n_classes))
    Y[np.arange(m), y] = 1
    return Y