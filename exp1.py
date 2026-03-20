import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================== 1. 读取 Excel 数据 ====================
# 情况 A：训练数据和测试数据分别存放在两个独立的 Excel 文件中
# 假设文件 'train.xlsx' 和 'test.xlsx' 都在当前目录下
# 每个文件假设有两列：第一列为 x，第二列为 y，且没有表头（即 header=None）
# 如果文件有表头，请去掉 header=None 并确保列名为 'x' 和 'y' 或自行调整

train_file = r'C:\Users\HP\Desktop\PRML\train_file.xlsx'
test_file  = r'C:\Users\HP\Desktop\PRML\test_file.xlsx'

# 读取训练集
train_data = pd.read_excel(train_file, header=None, names=['x', 'y'])
# 读取测试集
test_data  = pd.read_excel(test_file, header=None, names=['x', 'y'])

# 情况 B：如果训练和测试数据在同一个 Excel 文件的两个不同工作表中
# 例如文件 'data.xlsx' 中有两个 sheet，名为 'train' 和 'test'
# 则可以使用以下代码（请将上面的读取部分注释掉，改用下面的代码）
# excel_file = 'data.xlsx'
# train_data = pd.read_excel(excel_file, sheet_name='train', header=None, names=['x', 'y'])
# test_data  = pd.read_excel(excel_file, sheet_name='test', header=None, names=['x', 'y'])

# 提取特征和标签（假设数据格式为两列：x, y）
X_train = train_data['x'].values.reshape(-1, 1)
y_train = train_data['y'].values
X_test  = test_data['x'].values.reshape(-1, 1)
y_test  = test_data['y'].values

# 添加偏置项（一列1）
X_train_b = np.c_[np.ones((X_train.shape[0], 1)), X_train]
X_test_b  = np.c_[np.ones((X_test.shape[0], 1)), X_test]

# ==================== 2. 定义均方误差函数 ====================
def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

# ==================== 3. 最小二乘法 ====================
def least_squares(X, y):
    # w = (X^T X)^{-1} X^T y
    w = np.linalg.inv(X.T @ X) @ X.T @ y
    return w

w_ls = least_squares(X_train_b, y_train)
y_train_pred_ls = X_train_b @ w_ls
y_test_pred_ls = X_test_b @ w_ls
train_mse_ls = mse(y_train, y_train_pred_ls)
test_mse_ls = mse(y_test, y_test_pred_ls)

print("最小二乘法：")
print(f"  参数: 截距 = {w_ls[0]:.4f}, 斜率 = {w_ls[1]:.4f}")
print(f"  训练误差 (MSE): {train_mse_ls:.4f}")
print(f"  测试误差 (MSE): {test_mse_ls:.4f}\n")

# ==================== 4. 梯度下降法 ====================
def gradient_descent(X, y, lr=0.01, n_iter=1000):
    m, n = X.shape
    w = np.zeros(n)
    for i in range(n_iter):
        y_pred = X @ w
        gradient = (2/m) * X.T @ (y_pred - y)
        w -= lr * gradient
    return w

# 可能需要根据数据范围调整学习率和迭代次数
w_gd = gradient_descent(X_train_b, y_train, lr=0.01, n_iter=2000)
y_train_pred_gd = X_train_b @ w_gd
y_test_pred_gd = X_test_b @ w_gd
train_mse_gd = mse(y_train, y_train_pred_gd)
test_mse_gd = mse(y_test, y_test_pred_gd)

print("梯度下降法：")
print(f"  参数: 截距 = {w_gd[0]:.4f}, 斜率 = {w_gd[1]:.4f}")
print(f"  训练误差 (MSE): {train_mse_gd:.4f}")
print(f"  测试误差 (MSE): {test_mse_gd:.4f}\n")

# ==================== 5. 牛顿法 ====================
def newton_method(X, y, n_iter=1):
    m, n = X.shape
    w = np.zeros(n)
    H = (2/m) * X.T @ X   # Hessian 矩阵
    H_inv = np.linalg.inv(H)
    for i in range(n_iter):
        y_pred = X @ w
        gradient = (2/m) * X.T @ (y_pred - y)
        w -= H_inv @ gradient
    return w

w_newton = newton_method(X_train_b, y_train, n_iter=1)
y_train_pred_newton = X_train_b @ w_newton
y_test_pred_newton = X_test_b @ w_newton
train_mse_newton = mse(y_train, y_train_pred_newton)
test_mse_newton = mse(y_test, y_test_pred_newton)

print("牛顿法：")
print(f"  参数: 截距 = {w_newton[0]:.4f}, 斜率 = {w_newton[1]:.4f}")
print(f"  训练误差 (MSE): {train_mse_newton:.4f}")
print(f"  测试误差 (MSE): {test_mse_newton:.4f}\n")

# ==================== 可视化（英文版） ====================
plt.figure(figsize=(10,6))
plt.scatter(X_train, y_train, color='blue', alpha=0.6, label='Training data')
plt.scatter(X_test, y_test, color='green', alpha=0.6, label='Test data')
# 画出拟合直线（x 从最小到最大）
x_line = np.linspace(min(X_train.min(), X_test.min()), max(X_train.max(), X_test.max()), 100)
plt.plot(x_line, w_ls[0] + w_ls[1]*x_line, 'r-', label='Least Squares')
plt.plot(x_line, w_gd[0] + w_gd[1]*x_line, 'm--', label='Gradient Descent')
plt.plot(x_line, w_newton[0] + w_newton[1]*x_line, 'y-', label='Newton\'s Method')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.title('Linear Regression Comparison')
plt.show()