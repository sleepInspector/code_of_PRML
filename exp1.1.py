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

# ==================== 2. 特征标准化（重要） ====================
mean = X_train.mean()
std = X_train.std()

X_train = (X_train - mean) / std
X_test  = (X_test - mean) / std

# 添加偏置项
X_train_b = np.c_[np.ones((X_train.shape[0], 1)), X_train]
X_test_b  = np.c_[np.ones((X_test.shape[0], 1)), X_test]

# ==================== 3. MSE ====================
def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

# ==================== 4. 最小二乘法（稳定版） ====================
def least_squares(X, y):
    return np.linalg.pinv(X) @ y

w_ls = least_squares(X_train_b, y_train)

# ==================== 5. 梯度下降法（带收敛判断） ====================
def gradient_descent(X, y, lr=0.01, n_iter=5000, tol=1e-8):
    m, n = X.shape
    w = np.zeros(n)
    loss_history = []

    for i in range(n_iter):
        y_pred = X @ w
        loss = mse(y, y_pred)
        loss_history.append(loss)

        gradient = (2/m) * X.T @ (y_pred - y)
        w_new = w - lr * gradient

        # 收敛判断
        if np.linalg.norm(w_new - w) < tol:
            print(f"GD收敛于第 {i} 次迭代")
            break

        w = w_new

    return w, loss_history

w_gd, loss_history = gradient_descent(X_train_b, y_train, lr=0.05)

# ==================== 6. 牛顿法（一步收敛） ====================
def newton_method(X, y):
    m, n = X.shape
    H = (2/m) * X.T @ X
    gradient = (2/m) * X.T @ (X @ np.zeros(n) - y)
    w = np.zeros(n) - np.linalg.inv(H) @ gradient
    return w

w_newton = newton_method(X_train_b, y_train)

# ==================== 7. 误差计算 ====================
def evaluate(w, X_train, y_train, X_test, y_test):
    train_pred = X_train @ w
    test_pred  = X_test @ w
    return mse(y_train, train_pred), mse(y_test, test_pred)

train_mse_ls, test_mse_ls = evaluate(w_ls, X_train_b, y_train, X_test_b, y_test)
train_mse_gd, test_mse_gd = evaluate(w_gd, X_train_b, y_train, X_test_b, y_test)
train_mse_nt, test_mse_nt = evaluate(w_newton, X_train_b, y_train, X_test_b, y_test)

# ==================== 8. 打印结果 ====================
print("\n===== 参数对比 =====")
print(f"LS      : {w_ls}")
print(f"GD      : {w_gd}")
print(f"Newton  : {w_newton}")

print("\n===== 误差对比 (MSE) =====")
print(f"LS      Train: {train_mse_ls:.6f}, Test: {test_mse_ls:.6f}")
print(f"GD      Train: {train_mse_gd:.6f}, Test: {test_mse_gd:.6f}")
print(f"Newton  Train: {train_mse_nt:.6f}, Test: {test_mse_nt:.6f}")

# ==================== 9. 可视化拟合结果 ====================
plt.figure()
plt.scatter(X_train.flatten(), y_train, label='Train')
plt.scatter(X_test.flatten(), y_test, label='Test')

x_line = np.linspace(X_train.min(), X_train.max(), 100)
x_line_b = np.c_[np.ones((100, 1)), x_line]

plt.plot(x_line, x_line_b @ w_ls, label='LS')
plt.plot(x_line, x_line_b @ w_gd, linestyle='--', label='GD')
plt.plot(x_line, x_line_b @ w_newton, linestyle=':', label='Newton')

plt.xlabel('x (normalized)')
plt.ylabel('y')
plt.title('Linear Regression Comparison')
plt.legend()
plt.show()

# ==================== 10. GD收敛曲线（加分项） ====================
plt.figure()
plt.plot(loss_history)
plt.xlabel('Iteration')
plt.ylabel('MSE')
plt.title('Gradient Descent Convergence')
plt.show()