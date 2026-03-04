import numpy as np

# 1 Mean
def mean(x):
    return np.mean(x)

# 2 Median
def median(x):
    return np.median(x)

# 3 Variance
def variance(x):
    return np.var(x)

# 4 Standard Deviation
def std_dev(x):
    return np.std(x)

# 5 Sigmoid Function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# 6 ReLU Activation
def relu(x):
    return np.maximum(0, x)

# 7 Softmax Function
def softmax(x):
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)

# 8 Mean Squared Error
def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

# 9 Mean Absolute Error
def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

# 10 Gradient of simple function
def gradient(x):
    return 2 * x

# 11 Dot Product
def dot_product(a, b):
    return np.dot(a, b)

# 12 Learning Rate Update
def update_weight(w, lr, grad):
    return w - lr * grad

# 13 Min-Max Normalization
def minmax(x):
    return (x - np.min(x)) / (np.max(x) - np.min(x))

# 14 Z-score Normalization
def zscore(x):
    return (x - np.mean(x)) / np.std(x)

# 15 Log Loss
def log_loss(y_true, y_pred):
    epsilon = 1e-9
    return -np.mean(y_true * np.log(y_pred + epsilon) + (1 - y_true) * np.log(1 - y_pred + epsilon))