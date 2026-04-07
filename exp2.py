import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# 1. 数据生成函数
def make_moons_3d(n_samples=500, noise=0.1):
    # n_samples 是每个类的样本数
    t = np.linspace(0, 2 * np.pi, n_samples)
    x = 1.5 * np.cos(t)
    y = np.sin(t)
    z = np.sin(2 * t)

    X = np.vstack([np.column_stack([x, y, z]), np.column_stack([-x, y - 1, -z])])
    y = np.hstack([np.zeros(n_samples), np.ones(n_samples)])

    X += np.random.normal(scale=noise, size=X.shape)
    return X, y

# 2. 生成训练集和测试集
# 训练集: 共1000个数据 (每个类500个)
X_train, y_train = make_moons_3d(n_samples=500, noise=0.2)
# 测试集: 共500个数据 (每个类250个)，与训练集同分布
X_test, y_test = make_moons_3d(n_samples=250, noise=0.2)

# 3. 初始化分类器
classifiers = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "AdaBoost (DT)": AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2), n_estimators=100, random_state=42),
    "SVM (Linear Kernel)": SVC(kernel='linear', random_state=42),
    "SVM (Polynomial Kernel)": SVC(kernel='poly', degree=3, random_state=42),
    "SVM (RBF Kernel)": SVC(kernel='rbf', random_state=42)
}

# 4. 训练、预测与结果对比
print(f"{'Classifier':<25} | {'Test Accuracy':<15}")
print("-" * 45)

results = {}
for name, clf in classifiers.items():
    # 训练模型
    clf.fit(X_train, y_train)
    # 预测测试集
    y_pred = clf.predict(X_test)
    # 计算准确率
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name:<25} | {acc:.4f}")