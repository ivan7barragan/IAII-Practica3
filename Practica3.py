import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(x):
    return x * (1 - x)


class MLP:
    def __init__(self, n_inputs, n_hidden=3, n_outputs=1, learning_rate=0.1):
        self.W1 = np.random.randn(n_inputs, n_hidden)  
        self.b1 = np.zeros((1, n_hidden))              
        self.W2 = np.random.randn(n_hidden, n_outputs) 
        self.b2 = np.zeros((1, n_outputs))             
        self.lr = learning_rate

    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2

    def backward(self, X, y):
        error = y - self.a2
        d_output = error * sigmoid_deriv(self.a2)

        error_hidden = np.dot(d_output, self.W2.T)
        d_hidden = error_hidden * sigmoid_deriv(self.a1)

        self.W2 += self.lr * np.dot(self.a1.T, d_output)
        self.b2 += self.lr * np.sum(d_output, axis=0, keepdims=True)
        self.W1 += self.lr * np.dot(X.T, d_hidden)
        self.b1 += self.lr * np.sum(d_hidden, axis=0, keepdims=True)

    def train(self, X, y, epochs=10000):
        for i in range(epochs):
            output = self.forward(X)
            self.backward(X, y)
            if i % 1000 == 0:
                loss = np.mean((y - output) ** 2)
                print(f"Época {i} | Error: {loss:.6f}")


# Dataset simple: compuerta XOR
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])
y = np.array([[0], [1], [1], [0]])

mlp = MLP(n_inputs=2, n_hidden=3, n_outputs=1, learning_rate=0.5)
mlp.train(X, y, epochs=100000)

print("\nPredicciones finales:")
for x in X:
    print(f"Entrada: {x} -> Salida: {mlp.forward(x.reshape(1, -1))}")

