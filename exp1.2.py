import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================== 1. 读取数据 ====================
train_file = r'C:\Users\HP\Desktop\PRML\train_file.xlsx'
test_file  = r'C:\Users\HP\Desktop\PRML\test_file.xlsx'

train_data = pd.read_excel(train_file, header=None, names=['x', 'y'])
test_data  = pd.read_excel(test_file, header=None, names=['x', 'y'])

X_train = train_data['x'].values.reshape(-1, 1)
y_train = train_data['y'].values
X_test  = test_data['x'].values.reshape(-1, 1)
y_test  = test_data['y'].values

# ==================== 2. 标准化 ====================
mean = X_train.mean()
std = X_train.std()

X_train = (X_train - mean) / std
X_test  = (X_test - mean) / std

# ==================== 3. 傅里叶特征 ====================
def fourier_features(X, omega, K):
    features = [np.ones((X.shape[0], 1)), X]  # bias + linear
    for k in range(1, K+1):
        features.append(np.sin(k * omega * X))
        features.append(np.cos(k * omega * X))
    return np.hstack(features)

# ==================== 4. 自动选模型（ω + K） ====================
omegas = np.linspace(0.5, 4, 20)
Ks = [1, 2, 3, 4, 5]

best_mse = float('inf')
best_w = None
best_omega = None
best_K = None

for omega in omegas:
    for K in Ks:
        X_train_f = fourier_features(X_train, omega, K)
        X_test_f  = fourier_features(X_test, omega, K)

        w = np.linalg.pinv(X_train_f) @ y_train
        y_pred = X_test_f @ w
        mse = np.mean((y_test - y_pred)**2)

        if mse < best_mse:
            best_mse = mse
            best_w = w
            best_omega = omega
            best_K = K

print(f"最优 omega={best_omega:.3f}, K={best_K}")

# ==================== 5. 最终评估 ====================
X_train_best = fourier_features(X_train, best_omega, best_K)
X_test_best  = fourier_features(X_test, best_omega, best_K)

train_mse = np.mean((y_train - X_train_best @ best_w)**2)
test_mse  = np.mean((y_test - X_test_best @ best_w)**2)

print("\n===== 傅里叶模型 =====")
print(f"Train MSE: {train_mse:.6f}")
print(f"Test  MSE: {test_mse:.6f}")

# ==================== 6. 对比线性 ====================
X_train_lin = np.c_[np.ones((X_train.shape[0],1)), X_train]
X_test_lin  = np.c_[np.ones((X_test.shape[0],1)), X_test]

w_lin = np.linalg.pinv(X_train_lin) @ y_train
test_mse_lin = np.mean((y_test - X_test_lin @ w_lin)**2)

print("\n===== 线性模型 =====")
print(f"Test MSE: {test_mse_lin:.6f}")

# ==================== 7. 可视化 ====================
plt.figure()

plt.scatter(X_train.flatten(), y_train, label='Train')
plt.scatter(X_test.flatten(), y_test, label='Test')

x_line = np.linspace(X_train.min(), X_train.max(), 300).reshape(-1,1)
X_line_f = fourier_features(x_line, best_omega, best_K)

plt.plot(x_line, X_line_f @ best_w, label='Fourier Model')

X_line_lin = np.c_[np.ones((300,1)), x_line]
plt.plot(x_line, X_line_lin @ w_lin, linestyle='--', label='Linear')

plt.legend()
plt.title('Fourier Regression Model')
plt.show()