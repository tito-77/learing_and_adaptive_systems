import numpy as np

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def initialize_parameters(layer_sizes):
    params = {}

    for i in range(1, len(layer_sizes)):
        params[f"W{i}"] = np.random.randn(
            layer_sizes[i], layer_sizes[i-1]
        ) * 0.01

        params[f"b{i}"] = np.zeros((layer_sizes[i], 1))

    return params


def forward(X, params):
    cache = {"A0": X}
    L = len(params) // 2

    # Hidden layers
    for i in range(1, L):
        Z = np.dot(params[f"W{i}"], cache[f"A{i-1}"]) + params[f"b{i}"]
        A = relu(Z)

        cache[f"Z{i}"] = Z
        cache[f"A{i}"] = A

    # Output layer
    ZL = np.dot(params[f"W{L}"], cache[f"A{L-1}"]) + params[f"b{L}"]
    AL = sigmoid(ZL)

    cache[f"Z{L}"] = ZL
    cache[f"A{L}"] = AL

    return AL, cache


def compute_loss(AL, Y):
    m = Y.shape[1]
    epsilon = 1e-8   # avoid log(0)

    loss = -(1/m) * np.sum(
        Y * np.log(AL + epsilon) +
        (1 - Y) * np.log(1 - AL + epsilon)
    )

    return loss

def backward(params, cache, X, Y):
    grads = {}
    L = len(params) // 2
    m = X.shape[1]

    AL = cache[f"A{L}"]
    dZ = AL - Y

    for i in reversed(range(1, L + 1)):
        A_prev = cache[f"A{i-1}"]

        grads[f"dW{i}"] = (1/m) * np.dot(dZ, A_prev.T)
        grads[f"db{i}"] = (1/m) * np.sum(dZ, axis=1, keepdims=True)

        if i > 1:
            dA_prev = np.dot(params[f"W{i}"].T, dZ)
            dZ = dA_prev * relu_derivative(cache[f"Z{i-1}"])

    return grads

def update(params, grads, learning_rate):
    L = len(params) // 2

    for i in range(1, L + 1):
        params[f"W{i}"] -= learning_rate * grads[f"dW{i}"]
        params[f"b{i}"] -= learning_rate * grads[f"db{i}"]

    return params

def train_test_split(X, Y, test_size=0.2):
    m = X.shape[1]
    indices = np.random.permutation(m)

    test_count = int(m * test_size)

    test_idx = indices[:test_count]
    train_idx = indices[test_count:]

    X_train = X[:, train_idx]
    Y_train = Y[:, train_idx]

    X_test = X[:, test_idx]
    Y_test = Y[:, test_idx]

    return X_train, X_test, Y_train, Y_test

def train(X, Y, layer_sizes, epochs=2000, learning_rate=0.1):
    params = initialize_parameters(layer_sizes)

    for epoch in range(epochs):
        AL, cache = forward(X, params)

        loss = compute_loss(AL, Y)

        grads = backward(params, cache, X, Y)

        params = update(params, grads, learning_rate)

        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")

    return params

def predict(X, params):
    AL, _ = forward(X, params)
    predictions = (AL > 0.5).astype(int)
    return predictions

X = np.array([
    [0, 0, 1, 1],
    [0, 1, 0, 1]
])

Y = np.array([
    [0, 1, 1, 0]
])


X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25)



layer_sizes = [2, 4, 4, 1]

params = train(
    X_train,
    Y_train,
    layer_sizes,
    epochs=2000,
    learning_rate=0.1
)



Y_pred = predict(X_test, params)

accuracy = np.mean(Y_pred == Y_test)

print("\nPredictions:", Y_pred)
print("Actual:", Y_test)
print("Test Accuracy:", accuracy)

# Epoch 0, Loss: 0.6931
# Epoch 100, Loss: 0.6370
# Epoch 200, Loss: 0.6365
# Epoch 300, Loss: 0.6365
# Epoch 400, Loss: 0.6365
# Epoch 500, Loss: 0.6365
# Epoch 600, Loss: 0.6365
# Epoch 700, Loss: 0.6365
# Epoch 800, Loss: 0.6365
# Epoch 900, Loss: 0.6365
# Epoch 1000, Loss: 0.6365
# Epoch 1100, Loss: 0.6365
# Epoch 1200, Loss: 0.6365
# Epoch 1300, Loss: 0.6365
# Epoch 1400, Loss: 0.6365
# Epoch 1500, Loss: 0.6365
# Epoch 1600, Loss: 0.6365
# Epoch 1700, Loss: 0.6365
# Epoch 1800, Loss: 0.6365
# Epoch 1900, Loss: 0.6365
#
# Predictions: [[1]]
# Actual: [[0]]
# Test Accuracy: 0.0
