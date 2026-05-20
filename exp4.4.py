import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
import matplotlib.pyplot as plt
import torch.optim as optim


# ==========================================
# 1. 三种不同的位置编码实现
# ==========================================

# 变体 A: 原论文的正弦/余弦位置编码 (Sinusoidal)
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(SinusoidalPositionalEncoding, self).__init__()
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


# 变体 B: 绝对学习位置编码 (Learned Absolute)
class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(LearnedPositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        # 用一个 Embedding 层让模型自己学习每个绝对位置的表示
        self.pe = nn.Embedding(max_len, d_model)

    def forward(self, x):
        seq_len = x.size(1)
        # 生成 [0, 1, ..., seq_len-1] 的位置索引
        positions = torch.arange(0, seq_len, device=x.device).unsqueeze(0)
        # 加上学习到的位置向量
        x = x + self.pe(positions)
        return self.dropout(x)


# 变体 C: 无位置编码 (No PE)
class NoPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(NoPositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # 彻底摆烂，不加任何位置信息，直接返回
        return self.dropout(x)


# ==========================================
# 2. 核心网络组件 (复用标准 Transformer 模块)
# ==========================================
def attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None: p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn


class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()
        self.d_k = d_model // h
        self.h = h
        self.linears = nn.ModuleList([copy.deepcopy(nn.Linear(d_model, d_model)) for _ in range(4)])
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        if mask is not None: mask = mask.unsqueeze(1)
        nbatches = query.size(0)
        query, key, value = [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
                             for l, x in zip(self.linears, (query, key, value))]
        x, _ = attention(query, key, value, mask=mask, dropout=self.dropout)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)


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


class EncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = nn.ModuleList([copy.deepcopy(SublayerConnection(size, dropout)) for _ in range(2)])

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)


# 动态可替换位置编码的 Transformer 序列模型
class TransformerWithDynamicPE(nn.Module):
    def __init__(self, vocab_size, pe_module, N=2, d_model=128, d_ff=256, dropout=0.1):
        super(TransformerWithDynamicPE, self).__init__()
        # 核心改动：这里的 PE 模块是通过参数传进来的
        self.embed = nn.Sequential(nn.Embedding(vocab_size, d_model), pe_module)
        attn = MultiHeadedAttention(h=4, d_model=d_model, dropout=dropout)
        ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.layers = nn.ModuleList(
            [copy.deepcopy(EncoderLayer(d_model, copy.deepcopy(attn), copy.deepcopy(ff), dropout)) for _ in range(N)])
        self.norm = nn.LayerNorm(d_model)
        self.generator = nn.Linear(d_model, vocab_size)

    def forward(self, x, mask=None):
        x = self.embed(x)
        for layer in self.layers:
            x = layer(x, mask)
        return F.log_softmax(self.generator(self.norm(x)), dim=-1)


# ==========================================
# 3. 实验运行：序列反转任务对比
# ==========================================
def generate_synthetic_data(vocab_size, batch_size, seq_len):
    data = torch.randint(1, vocab_size, (batch_size, seq_len))
    target = torch.flip(data, dims=[1])
    return data, target


def run_pe_experiment():
    vocab_size = 50
    seq_len = 15
    batch_size = 32
    epochs = 150
    d_model = 128

    print("--- 初始化三种不同位置编码的模型 ---")
    model_sinusoidal = TransformerWithDynamicPE(vocab_size, SinusoidalPositionalEncoding(d_model), d_model=d_model)
    model_learned = TransformerWithDynamicPE(vocab_size, LearnedPositionalEncoding(d_model), d_model=d_model)
    model_no_pe = TransformerWithDynamicPE(vocab_size, NoPositionalEncoding(d_model), d_model=d_model)

    opt_sin = optim.Adam(model_sinusoidal.parameters(), lr=0.001)
    opt_learn = optim.Adam(model_learned.parameters(), lr=0.001)
    opt_no = optim.Adam(model_no_pe.parameters(), lr=0.001)

    criterion = nn.NLLLoss()

    history_sin = []
    history_learn = []
    history_no = []

    print("--- 开始训练对比 ---")
    for epoch in range(epochs):
        data, target = generate_synthetic_data(vocab_size, batch_size, seq_len)

        # 1. 训练 Sinusoidal PE
        opt_sin.zero_grad()
        out_sin = model_sinusoidal(data)
        loss_sin = criterion(out_sin.view(-1, vocab_size), target.view(-1))
        loss_sin.backward()
        opt_sin.step()
        history_sin.append(loss_sin.item())

        # 2. 训练 Learned PE
        opt_learn.zero_grad()
        out_learn = model_learned(data)
        loss_learn = criterion(out_learn.view(-1, vocab_size), target.view(-1))
        loss_learn.backward()
        opt_learn.step()
        history_learn.append(loss_learn.item())

        # 3. 训练 No PE
        opt_no.zero_grad()
        out_no = model_no_pe(data)
        loss_no = criterion(out_no.view(-1, vocab_size), target.view(-1))
        loss_no.backward()
        opt_no.step()
        history_no.append(loss_no.item())

        if (epoch + 1) % 30 == 0:
            print(
                f"Epoch {epoch + 1:03d} | Sinusoidal: {loss_sin.item():.4f} | Learned: {loss_learn.item():.4f} | No PE: {loss_no.item():.4f}")

    # ==========================================
    # 可视化部分
    # ==========================================
    plt.figure(figsize=(10, 6))
    plt.plot(history_sin, label="Sinusoidal PE (Original)", color='blue', linewidth=2)
    plt.plot(history_learn, label="Learned Absolute PE", color='green', linewidth=2, linestyle='-.')
    plt.plot(history_no, label="No Positional Encoding", color='red', linewidth=2, linestyle='--')

    plt.title("Ablation Study on Positional Encoding (Sequence Reversal Task)", fontsize=14)
    plt.xlabel("Training Steps (Epochs)", fontsize=12)
    plt.ylabel("NLL Loss", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)

    plt.savefig("pe_ablation_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()
    print("\nLoss 对比曲线已生成并保存为 pe_ablation_comparison.png")


if __name__ == "__main__":
    run_pe_experiment()