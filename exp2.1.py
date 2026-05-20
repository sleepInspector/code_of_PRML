import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ==========================================
# 0. 全局设置与保存路径初始化
# ==========================================
# 创建保存图片的文件夹
save_dir = "PRML_实验配图"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

sns.set_theme(style="whitegrid", palette="muted")
my_cmap = ListedColormap(['#FF6B6B', '#4ECDC4'])

print(f"[*] 开始运行实验... 图片将自动保存至文件夹: ./{save_dir}/")


# ==========================================
# 1. 数据生成函数
# ==========================================
def make_moons_3d(n_samples=500, noise=0.1):
    t = np.linspace(0, 2 * np.pi, n_samples)
    x = 1.5 * np.cos(t)
    y = np.sin(t)
    z = np.sin(2 * t)

    X = np.vstack([np.column_stack([x, y, z]), np.column_stack([-x, y - 1, -z])])
    y_labels = np.hstack([np.zeros(n_samples), np.ones(n_samples)])

    X += np.random.normal(scale=noise, size=X.shape)
    return X, y_labels


X_train, y_train = make_moons_3d(n_samples=500, noise=0.2)
X_test, y_test = make_moons_3d(n_samples=250, noise=0.2)


# ==========================================
# 2. 图像绘制与自动保存 - 数据分布图
# ==========================================
def plot_advanced_distribution(X, y, title, filename):
    fig = plt.figure(figsize=(12, 10))
    fig.suptitle(f'Dataset Distribution Overview: {title}', fontsize=16, fontweight='bold', y=0.95)

    ax1 = fig.add_subplot(221, projection='3d')
    scatter = ax1.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap=my_cmap, edgecolor='k', s=40, alpha=0.8)
    ax1.set_title('3D Spatial Manifold')
    ax1.legend(*scatter.legend_elements(), title="Class Label", loc="upper right")

    ax2 = fig.add_subplot(222)
    sns.scatterplot(x=X[:, 0], y=X[:, 1], hue=y, palette=['#FF6B6B', '#4ECDC4'], ax=ax2, edgecolor='black', alpha=0.7)
    ax2.set_title('XY Plane Projection')

    ax3 = fig.add_subplot(223)
    sns.scatterplot(x=X[:, 1], y=X[:, 2], hue=y, palette=['#FF6B6B', '#4ECDC4'], ax=ax3, edgecolor='black', alpha=0.7)
    ax3.set_title('YZ Plane Projection')

    ax4 = fig.add_subplot(224)
    sns.scatterplot(x=X[:, 2], y=X[:, 0], hue=y, palette=['#FF6B6B', '#4ECDC4'], ax=ax4, edgecolor='black', alpha=0.7)
    ax4.set_title('ZX Plane Projection')

    plt.tight_layout()
    # 核心修改：保存高分辨率图片并关闭画板
    save_path = os.path.join(save_dir, f"{filename}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[+] 成功保存: {save_path}")


plot_advanced_distribution(X_train, y_train, "Train Set (N=1000)", "01_Train_Set_Distribution")

# ==========================================
# 3. 初始化并训练模型
# ==========================================
classifiers = {
    "Decision Tree": DecisionTreeClassifier(criterion='entropy', random_state=42),
    "AdaBoost": AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2), n_estimators=100, random_state=42),
    "SVM-Linear": SVC(kernel='linear', C=1.0, random_state=42),
    "SVM-Poly": SVC(kernel='poly', degree=3, random_state=42),
    "SVM-RBF": SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
}

results_dict = {}
models_fitted = {}

for name, clf in classifiers.items():
    clf.fit(X_train, y_train)
    models_fitted[name] = clf
    y_pred = clf.predict(X_test)

    results_dict[name] = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred)
    }

# ==========================================
# 4. 图像绘制与自动保存 - 性能指标热力图
# ==========================================
df_results = pd.DataFrame(results_dict).T

plt.figure(figsize=(10, 6))
sns.heatmap(df_results, annot=True, fmt=".4f", cmap="YlGnBu", cbar=True, linewidths=2, linecolor='white')
plt.title('Performance Metrics Heatmap on Test Set', fontsize=14, fontweight='bold', pad=15)
plt.ylabel('Algorithms', fontsize=12)
plt.xlabel('Evaluation Metrics', fontsize=12)
plt.xticks(rotation=0)
plt.yticks(rotation=0)
plt.tight_layout()

# 保存热力图
save_path_heat = os.path.join(save_dir, "02_Metrics_Heatmap.png")
plt.savefig(save_path_heat, dpi=300, bbox_inches='tight')
plt.close()
print(f"[+] 成功保存: {save_path_heat}")

# ==========================================
# 5. 图像绘制与自动保存 - 混淆矩阵
# ==========================================
fig, axes = plt.subplots(1, 5, figsize=(22, 4))
fig.suptitle('Confusion Matrices Analysis (Test Set)', fontsize=16, fontweight='bold', y=1.05)
cm_cmap = sns.light_palette("indigo", as_cmap=True)

for ax, (name, clf) in zip(axes, models_fitted.items()):
    y_pred = clf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(cm, annot=True, fmt="d", cmap=cm_cmap, cbar=False, ax=ax,
                linewidths=1, linecolor='gray', square=True,
                annot_kws={"size": 14, "weight": "bold"})

    ax.set_title(name, fontsize=13, pad=10)
    ax.set_xlabel('Predicted Label')
    if ax == axes[0]:
        ax.set_ylabel('True Label')
    else:
        ax.set_ylabel('')

plt.tight_layout()

# 保存混淆矩阵
save_path_cm = os.path.join(save_dir, "03_Confusion_Matrices.png")
plt.savefig(save_path_cm, dpi=300, bbox_inches='tight')
plt.close()
print(f"[+] 成功保存: {save_path_cm}")

# ==========================================
# 6. 控制台输出表格数据
# ==========================================
print("\n" + "=" * 45)
print("=== Model Performance on Test Set ===")
print("=" * 45)
print(df_results.to_string())
print("=" * 45)
print("[*] 全部任务执行完毕！请去文件夹查看生成的配图。")