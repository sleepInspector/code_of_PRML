import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# 设置随机种子，保证每次运行结果一致
tf.random.set_seed(42)
np.random.seed(42)


# ==========================================
# 1. 定义数据预处理函数 (时间序列滑窗)
# ==========================================
def series_to_supervised(data, n_in=1, n_out=1, dropnan=True):
    n_vars = 1 if type(data) is list else data.shape[1]
    df = pd.DataFrame(data)
    cols, names = list(), list()
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [('var%d(t-%d)' % (j + 1, i)) for j in range(n_vars)]
    for i in range(0, n_out):
        cols.append(df.shift(-i))
        if i == 0:
            names += [('var%d(t)' % (j + 1)) for j in range(n_vars)]
        else:
            names += [('var%d(t+%d)' % (j + 1, i)) for j in range(n_vars)]
    agg = pd.concat(cols, axis=1)
    agg.columns = names
    if dropnan:
        agg.dropna(inplace=True)
    return agg


def clean_and_process_data(filepath):
    """
    根据截图的精确表头定制的清洗与特征工程函数
    """
    df = pd.read_csv(filepath)

    # 丢弃无用的行号 (如果有的话)
    if 'No' in df.columns:
        df.drop('No', axis=1, inplace=True)

    # 1. 处理缺失值 (根据截图，目标列叫 pollution)
    df['pollution'] = df['pollution'].ffill().bfill()

    # 2. 提取时间特征并进行周期性编码
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df['hour'] = df['date'].dt.hour
        df['month'] = df['date'].dt.month

        # 正余弦编码让模型理解 23 点和 0 点是相连的
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        # 提取完后，删掉原始的 date, hour, month，因为神经网络只吃 float
        df.drop(['date', 'hour', 'month'], axis=1, inplace=True)

    # 3. 风向独热编码 (根据截图，风向列叫 wnd_dir)
    if 'wnd_dir' in df.columns:
        df = pd.get_dummies(df, columns=['wnd_dir'], prefix='wind')

    # 确保所有数据都是浮点数类型
    df = df.astype('float32')

    # 4. 【至关重要】：强制将 pollution 移到第 0 列！
    # 这决定了滑窗后，我们能准确无误地切分出 Y 值
    cols = df.columns.tolist()
    cols.insert(0, cols.pop(cols.index('pollution')))
    df = df[cols]

    return df


# ==========================================
# 2. 读取、处理与特征对齐
# ==========================================
print("正在读取并进行特征工程处理...")
train_df = clean_and_process_data('LSTM-Multivariate_pollution.csv')
test_df = clean_and_process_data('pollution_test_data1.csv')

# 【防呆设计】：使用独热编码后，测试集可能风向种类比训练集少。
# 必须对齐两个表格的列，缺少的列用 0 填充。
train_df, test_df = train_df.align(test_df, join='left', axis=1, fill_value=0)

n_features = train_df.shape[1]
print(f"经过特征工程后，参与训练的特征总数量为: {n_features} 个")

# 单独为目标值准备一个反归一化器 (彻底告别重命名带来的麻烦)
target_scaler = MinMaxScaler()
target_scaler.fit(train_df[['pollution']])

# 对全部特征进行归一化
scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_df.values)
test_scaled = scaler.transform(test_df.values)

# ==========================================
# 3. 转换为监督学习格式 (24小时滑窗)
# ==========================================
n_hours = 24
train_reframed = series_to_supervised(train_scaled, n_hours, 1)
test_reframed = series_to_supervised(test_scaled, n_hours, 1)

n_obs = n_hours * n_features
train_values = train_reframed.values
test_values = test_reframed.values

# 前 n_obs 列是 X (过去24小时数据)，倒数第 n_features 列是当前时刻 t 的 pollution
train_X_raw, train_y = train_values[:, :n_obs], train_values[:, -n_features]
test_X_raw, test_y = test_values[:, :n_obs], test_values[:, -n_features]

train_X = train_X_raw.reshape((train_X_raw.shape[0], n_hours, n_features))
test_X = test_X_raw.reshape((test_X_raw.shape[0], n_hours, n_features))

print(f"数据准备完毕！模型输入形状: {train_X.shape}")

# ==========================================
# 4. 构建模型 (吸收参考代码的优质拓扑结构)
# ==========================================
model = Sequential()
model.add(LSTM(64, input_shape=(train_X.shape[1], train_X.shape[2]), return_sequences=True))
model.add(Dropout(0.2))

model.add(LSTM(32, return_sequences=False))
model.add(Dropout(0.2))

# Dense 过渡层提纯特征
model.add(Dense(16, activation='relu'))
model.add(Dropout(0.2))

# 输出层
model.add(Dense(1, activation='linear'))

model.compile(loss='mse', optimizer='adam')

# ==========================================
# 5. 训练模型
# ==========================================
print("开始训练模型...")
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)

history = model.fit(train_X, train_y,
                    epochs=100,
                    batch_size=32,
                    validation_data=(test_X, test_y),
                    verbose=2,
                    shuffle=False,
                    callbacks=[early_stop])

# ==========================================
# 6. 模型预测与反归一化
# ==========================================
print("进行预测与评估...")
yhat = model.predict(test_X)

# 极简反归一化
inv_yhat = target_scaler.inverse_transform(yhat)
inv_y = target_scaler.inverse_transform(test_y.reshape(-1, 1))

# ==========================================
# 7. 评估与可视化结果
# ==========================================
mae = mean_absolute_error(inv_y, inv_yhat)
mse = mean_squared_error(inv_y, inv_yhat)
rmse = np.sqrt(mse)

print("\n========== 测试集评估结果 ==========")
print(f"MAE : {mae:.3f} ug/m^3")
print(f"MSE : {mse:.3f}")
print(f"RMSE: {rmse:.3f} ug/m^3")
print("====================================")

# 绘制 Loss 曲线和对比图
plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss over Epochs')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(inv_y[:200], label='Actual Pollution', color='blue', alpha=0.7)
plt.plot(inv_yhat[:200], label='Predicted Pollution', color='red', alpha=0.7)
plt.title(f'Prediction vs Actual (First 200 Hours)')
plt.legend()

plt.tight_layout()
plt.show()