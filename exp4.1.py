import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. 位置编码 (Positional Encoding)
# ==========================================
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


# ==========================================
# 2. 注意力计算函数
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


# ==========================================
# 3. 多头注意力机制 (Multi-Head Attention)
# ==========================================
class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1)

        nbatches = query.size(0)
        query, key, value = [
            l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for l, x in zip(self.linears, (query, key, value))
        ]

        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)


# ==========================================
# 4. 前馈神经网络 (Feed-Forward Network)
# ==========================================
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


# ==========================================
# 5. 残差连接与层归一化 (Add & Norm)
# ==========================================
class SublayerConnection(nn.Module):
    def __init__(self, size, dropout=0.1):
        super(SublayerConnection, self).__init__()
        self.norm = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        # 按照原论文实现：x + Sublayer(x) 然后再 LayerNorm
        return self.norm(x + self.dropout(sublayer(x)))


# ==========================================
# 6. 编码器与解码器层
# ==========================================
def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class EncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)


class DecoderLayer(nn.Module):
    def __init__(self, size, self_attn, src_attn, feed_forward, dropout=0.1):
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        m = memory
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)


# ==========================================
# 7. 编码器与解码器模块
# ==========================================
class Encoder(nn.Module):
    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = nn.LayerNorm(layer.size)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class Decoder(nn.Module):
    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = nn.LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


# ==========================================
# 8. 完整 Transformer 模型
# ==========================================
class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
        super(Transformer, self).__init__()

        c = copy.deepcopy
        attn = MultiHeadedAttention(h, d_model, dropout)
        ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        pe = PositionalEncoding(d_model, dropout=dropout)

        self.encoder = Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N)
        self.decoder = Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N)

        self.src_embed = nn.Sequential(nn.Embedding(src_vocab, d_model), c(pe))
        self.tgt_embed = nn.Sequential(nn.Embedding(tgt_vocab, d_model), c(pe))

        self.generator = nn.Linear(d_model, tgt_vocab)

    def forward(self, src, tgt, src_mask, tgt_mask):
        memory = self.encoder(self.src_embed(src), src_mask)
        output = self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)
        return F.log_softmax(self.generator(output), dim=-1)


# ==========================================
# 测试代码：验证模型是否能跑通
# ==========================================
if __name__ == "__main__":
    # 超参数设定
    src_vocab_size = 1000
    tgt_vocab_size = 1000
    d_model = 512
    batch_size = 1
    seq_len = 10

    # 实例化模型
    model = Transformer(src_vocab=src_vocab_size, tgt_vocab=tgt_vocab_size, d_model=d_model)

    # 生成随机输入数据模拟 batch
    src = torch.randint(0, src_vocab_size, (batch_size, seq_len))
    tgt = torch.randint(0, tgt_vocab_size, (batch_size, seq_len))

    # 生成基础掩码 (实际应用中，tgt_mask 需要加上下三角矩阵来遮蔽未来词)
    src_mask = torch.ones(batch_size, 1, seq_len)
    tgt_mask = torch.ones(batch_size, seq_len, seq_len)  # 简化测试用

    # 前向传播
    out = model(src, tgt, src_mask, tgt_mask)

    print("模型输出形状:", out.shape)
    print("预期形状: (batch_size, seq_len, tgt_vocab_size) ->", (batch_size, seq_len, tgt_vocab_size))
    # ==========================================
    # 可视化部分：提取注意力权重并绘制热力图
    # ==========================================
    # 提取解码器最后一层的“自注意力”权重 (shape: [batch, heads, seq_len, seq_len])
    # 为了简化，我们取第一个样本的第一个注意力头 (Head 0) 的权重
    attn_weights = model.decoder.layers[-1].self_attn.attn[0, 0].detach().cpu().numpy()

    plt.figure(figsize=(8, 6))
    sns.heatmap(attn_weights, cmap="YlGnBu", annot=True, fmt=".2f", cbar=True)
    plt.title("Self-Attention Map (Decoder Last Layer, Head 0)")
    plt.xlabel("Key (Input Positions)")
    plt.ylabel("Query (Output Positions)")

    # 保存图片方便写报告
    plt.savefig("attention_map.png", dpi=300, bbox_inches='tight')
    plt.show()
    print("注意力热力图已生成并保存为 attention_map.png")