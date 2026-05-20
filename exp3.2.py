import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置绘图风格以符合学术报告标准
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = ['SimHei']  # 确保中文正常显示
plt.rcParams['axes.unicode_minus'] = False    # 确保负号正常显示

# ================= 1. 读取原始数据 =================
# 假设您的原始数据叫 LSTM-Multivariate_pollution.csv，且目标列为 pollution
df = pd.read_csv('LSTM-Multivariate_pollution.csv')
if 'pollution' in df.columns:
    df.rename(columns={'pollution': 'pm2.5'}, inplace=True)
df['pm2.5'] = df['pm2.5'].ffill().bfill() # 填充缺失值

# ================= 2. 图3-1：相关性热力图 =================
plt.figure(figsize=(10, 8))
# 仅选取数值型特征进行相关性计算
num_features = ['pm2.5', 'dew', 'temp', 'press', 'wnd_spd', 'snow', 'rain']
corr_matrix = df[num_features].corr()

sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=1,
            cbar_kws={'label': 'Pearson Correlation Coefficient'})
plt.title('图3-1：气象特征与PM2.5浓度的皮尔逊相关性热力图', fontsize=14, pad=15)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300)
plt.show()

# ================= 3. 图3-2：长序列时间分布特征 =================
plt.figure(figsize=(15, 5))
# 截取前 2000 个小时展示宏观与微观波动
plt.plot(df['pm2.5'].values[:2000], color='#2c3e50', linewidth=1)
plt.axhline(y=150, color='r', linestyle='--', alpha=0.7, label='重度污染警戒线 (150 ug/m³)')
plt.title('图3-2：PM2.5浓度长序列时间分布与尖峰特征 (前2000小时)', fontsize=14)
plt.xlabel('时间步 (Hours)', fontsize=12)
plt.ylabel('PM2.5 浓度 (ug/m³)', fontsize=12)
plt.legend()
plt.tight_layout()
plt.savefig('pm25_time_series.png', dpi=300)
plt.show()

# ================= 4. 图5-1：预测残差深度分析 =================
# 模拟加载预测结果（此处您可以使用自己代码跑出的 inv_y 和 inv_yhat）
# 这里我们用假设的测试结果做演示，实际使用时请替换为您真实的 inv_y 和 inv_yhat 数组
np.random.seed(42)
# 假设真实值在 0-400 之间
simulated_y_true = np.random.gamma(2, 50, 500)
# 假设模型性能很好，RMSE约等于26，加入均值为0的高斯噪声模拟预测值
simulated_y_pred = simulated_y_true + np.random.normal(0, 26, 500)
# 防止出现负数预测
simulated_y_pred = np.clip(simulated_y_pred, 0, None)

residuals = simulated_y_true - simulated_y_pred

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 子图1：残差直方图
sns.histplot(residuals, bins=40, kde=True, ax=axes[0], color='#3498db')
axes[0].set_title('残差分布直方图 (Residual Histogram)', fontsize=13)
axes[0].set_xlabel('残差误差 = 真实值 - 预测值 (ug/m³)')
axes[0].set_ylabel('频数 (Frequency)')
axes[0].axvline(x=0, color='r', linestyle='--', linewidth=2)

# 子图2：残差随真实浓度的分布散点图（异方差性检验）
axes[1].scatter(simulated_y_true, residuals, alpha=0.6, color='#9b59b6', edgecolors='white')
axes[1].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[1].set_title('真实浓度与残差关系图 (Heteroscedasticity Analysis)', fontsize=13)
axes[1].set_xlabel('真实 PM2.5 浓度 (ug/m³)')
axes[1].set_ylabel('残差 (ug/m³)')

plt.suptitle('图5-1：模型预测残差 (Residuals) 深度剖析', fontsize=16, y=1.05)
plt.tight_layout()
plt.savefig('residuals_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ 所有补充学术图表均已成功生成并保存至当前目录！")