import numpy as np
import functions as fn

data = np.array([1,2,3,4,5])

print("Mean:", fn.mean(data))
print("Median:", fn.median(data))
print("Variance:", fn.variance(data))
print("Std Dev:", fn.std_dev(data))

x = np.array([-2,-1,0,1,2])

print("Sigmoid:", fn.sigmoid(x))
print("ReLU:", fn.relu(x))
print("Softmax:", fn.softmax(x))

y_true = np.array([1,0,1])
y_pred = np.array([0.9,0.1,0.8])

print("MSE:", fn.mse(y_true,y_pred))
print("MAE:", fn.mae(y_true,y_pred))

print("Gradient:", fn.gradient(5))

a = np.array([1,2,3])
b = np.array([4,5,6])

print("Dot Product:", fn.dot_product(a,b))

print("MinMax:", fn.minmax(data))
print("Zscore:", fn.zscore(data))

print("Log Loss:", fn.log_loss(y_true,y_pred))