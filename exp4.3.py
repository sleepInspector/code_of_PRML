import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim


# Q, K, V 的必要性： 如果我们只用Q与K （K, V合并为一个矩阵）对算法的影响是什么？

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
import torch.optim as optim
import matplotlib.pyplot as plt


# ==========================================
# 核心组件 (复用基础模块)
# ==========================================
def attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class SublayerConnection(nn.Module):
    def __init__(self, size, dropout=0.1):
        super(SublayerConnection, self).__init__()
        self.norm = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return self.norm(x + self.dropout(sublayer(x)))


def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


# ==========================================
# 重点修改区：两种不同的多头注意力机制
# ==========================================

# 1. 正常的独立 Q, K, V
class StandardMultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super(StandardMultiHeadedAttention, self).__init__()
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)  # 4个线性层：Q, K, V, Output
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        if mask is not None: mask = mask.unsqueeze(1)
        nbatches = query.size(0)
        query, key, value = [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
                             for l, x in zip(self.linears, (query, key, value))]
        x, _ = attention(query, key, value, mask=mask, dropout=self.dropout)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)


# 2. 修改版：K 和 V 合并 (忽略传入的 Value，强制 V = K)
class MergedKVMultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super(MergedKVMultiHeadedAttention, self).__init__()
        self.d_k = d_model // h
        self.h = h
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)  # 仅保留 K 的映射，去掉 V
        self.linear_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value=None, mask=None):  # value参数被废弃
        if mask is not None: mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        q = self.linear_q(query).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
        k = self.linear_k(key).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
        v = k  # 核心改动：强制 V = K

        x, _ = attention(q, k, v, mask=mask, dropout=self.dropout)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linear_out(x)


# ==========================================
# 层结构与模型组装 (为简化实验，仅使用 Encoder 作为分类器)
# ==========================================
class EncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)


class SimpleTransformerSequenceModel(nn.Module):
    """一个简化的序列到序列分类器，只用 Encoder 测试注意力机制的学习能力"""

    def __init__(self, vocab_size, attn_module, N=2, d_model=128, d_ff=512, dropout=0.1):
        super(SimpleTransformerSequenceModel, self).__init__()
        self.embed = nn.Sequential(nn.Embedding(vocab_size, d_model), PositionalEncoding(d_model, dropout=dropout))
        ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.layers = clones(EncoderLayer(d_model, copy.deepcopy(attn_module), copy.deepcopy(ff), dropout), N)
        self.norm = nn.LayerNorm(d_model)
        self.generator = nn.Linear(d_model, vocab_size)

    def forward(self, x, mask=None):
        x = self.embed(x)
        for layer in self.layers:
            x = layer(x, mask)
        return F.log_softmax(self.generator(self.norm(x)), dim=-1)


# ==========================================
# 3. 对比实验运行：序列反转任务
# ==========================================
def generate_synthetic_data(vocab_size, batch_size, seq_len):
    """生成简单的玩具数据：输入随机序列，目标是它的逆序"""
    data = torch.randint(1, vocab_size, (batch_size, seq_len))
    target = torch.flip(data, dims=[1])  # 目标为反转后的序列
    return data, target




# ==========================================
# 新增实验任务：联想记忆检索 (Associative Recall)
# ==========================================
def generate_associative_data(vocab_size, batch_size, num_pairs):
    """
    生成键值检索数据。
    格式: [K1, V1, K2, V2, ..., Kn, Vn, Query_K] -> Target_V
    我们使用序列分类的模式：模型看完全部序列后，预测最后一个 Query_K 对应的 Target_V。
    """
    seq_len = num_pairs * 2 + 1
    data = torch.zeros(batch_size, seq_len, dtype=torch.long)
    target = torch.zeros(batch_size, dtype=torch.long)

    for i in range(batch_size):
        # 随机生成无重复的 Key 和随机的 Value
        keys = torch.randperm(vocab_size - 1)[:num_pairs] + 1
        values = torch.randint(1, vocab_size, (num_pairs,))

        # 填入数据对
        for j in range(num_pairs):
            data[i, 2 * j] = keys[j]
            data[i, 2 * j + 1] = values[j]

        # 随机选择一个作为 Query
        query_idx = torch.randint(0, num_pairs, (1,)).item()
        data[i, -1] = keys[query_idx]  # 序列最后一位是我们要查的 Key
        target[i] = values[query_idx]  # 目标是对应的 Value

    return data, target


def run_associative_experiment():
    vocab_size = 50
    num_pairs = 5  # 序列里包含 5对 KV，总长度 = 5*2+1 = 11
    batch_size = 64
    epochs = 300  # 复杂任务需要多一点迭代

    print("\n--- 开始 任务B：联想记忆检索 (Associative Recall) 训练对比 ---")
    model_standard = SimpleTransformerSequenceModel(vocab_size, StandardMultiHeadedAttention(h=4, d_model=128))
    model_merged = SimpleTransformerSequenceModel(vocab_size, MergedKVMultiHeadedAttention(h=4, d_model=128))

    opt_standard = optim.Adam(model_standard.parameters(), lr=0.001)
    opt_merged = optim.Adam(model_merged.parameters(), lr=0.001)
    criterion = nn.NLLLoss()

    loss_history_standard = []
    loss_history_merged = []

    for epoch in range(epochs):
        data, target = generate_associative_data(vocab_size, batch_size, num_pairs)

        # 训练 Standard
        opt_standard.zero_grad()
        out_standard = model_standard(data)
        # 我们只关心序列最后一个时间步的输出去预测 Target
        loss_standard = criterion(out_standard[:, -1, :], target)
        loss_standard.backward()
        opt_standard.step()
        loss_history_standard.append(loss_standard.item())

        # 训练 Merged KV
        opt_merged.zero_grad()
        out_merged = model_merged(data)
        loss_merged = criterion(out_merged[:, -1, :], target)
        loss_merged.backward()
        opt_merged.step()
        loss_history_merged.append(loss_merged.item())

        if (epoch + 1) % 50 == 0:
            print(
                f"Epoch {epoch + 1:03d} | Standard Loss: {loss_standard.item():.4f} | Merged KV Loss: {loss_merged.item():.4f}")

    # ==========================================
    # 可视化部分
    # ==========================================
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history_standard, label="Standard (V != K)", color='blue', alpha=0.8)
    plt.plot(loss_history_merged, label="Ablation (V = K)", color='red', alpha=0.8, linestyle='--')

    plt.title("Associative Recall Task: QKV Decoupling is Essential", fontsize=14)
    plt.xlabel("Training Steps", fontsize=12)
    plt.ylabel("NLL Loss", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)

    plt.savefig("task_b_associative_recall.png", dpi=300, bbox_inches='tight')
    plt.show()
    print("图表已生成：task_b_associative_recall.png")


if __name__ == "__main__":
    run_associative_experiment()