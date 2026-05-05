import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from torch_geometric.nn import global_mean_pool 

# ==============================GCN 图编码器 ==============================
class GCN_Encoder(nn.Module):
    def __init__(self, input_dim, hid_dim, gnn_embed_dim, dropout): 
        super(GCN_Encoder, self).__init__()  # super的作用是调用父类nn.Module的构造函数
        self.input_dim = input_dim 
        self.hid_dim = hid_dim 
        self.relu = nn.ReLU() 
        self.dropout = nn.Dropout(dropout) 
        self.conv1 = GCNConv(input_dim, hid_dim) # GCN層1
        self.conv2 = GCNConv(hid_dim, hid_dim*2) # GCN層2
        self.conv3 = GCNConv(hid_dim*2, hid_dim*2) # GCN層3
        self.conv4 = GCNConv(hid_dim*2, gnn_embed_dim) # GCN層4

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = self.conv2(x, edge_index)
        x = x.relu()
        x = self.conv3(x, edge_index)
        x = x.relu()
        x = self.conv4(x, edge_index)
        x = self.dropout(x)
        
        # graph-level embedding
        # gnn_embedding = [batch_size, gnn_embed_dim]
        gnn_embedding = global_mean_pool(x, batch)  #global_mean_pool对每个图的节点特征取平均值，得到图的整体表示
        return gnn_embedding

# ==============================双向BiLSTM编码器==============================
class BiLSTM(nn.Module):
    """
    双向 LSTM 解码器：
    - 输入: Position (压缩后序列) + 全局 embedding(来自 GNN 或 CNN)
    - 输出: [batch, original_trg_seq_len, max_story]
    """
    def __init__(self, gnn_embed_dim, hid_dim, n_layers, dropout,
                 compression_rate=10, max_story=9):
        super(BiLSTM, self).__init__()
        assert compression_rate % 1 == 0 and compression_rate >= 1, \
            "compression_rate must be a multiple of 5 and >= 5!"
        self.gnn_embed_dim = gnn_embed_dim
        self.hid_dim = hid_dim
        self.n_layers = n_layers
        self.dropout = dropout
        self.compression_rate = compression_rate
        self.output_compression_rate = self.compression_rate
        self.max_story = max_story
        self.output_dim = max_story * self.output_compression_rate

        # 双向 LSTM：最后一维会变成 2 * hid_dim
        self.lstm = nn.LSTM(
            input_size=gnn_embed_dim + compression_rate,
            hidden_size=hid_dim,
            num_layers=n_layers,
            dropout=dropout,
            batch_first=True,
            bidirectional=True # 设置为双向
        )

        self.fc_out = nn.Sequential(
            nn.Linear(2 * hid_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, self.output_dim)
        )

    def forward(self, Position, gnn_embedding):
        # Position: [batch, src_seq_len]
        original_src_seq_len = int(Position.size(-1))
        original_trg_seq_len = original_src_seq_len

        assert self.compression_rate % 1 == 0 and self.compression_rate >= 1 \
               and original_src_seq_len % self.compression_rate == 0, \
            "compression_rate must divide original_src_seq_len!"
        # 压缩后的序列长度
        compressed_seq_len = int(original_src_seq_len / self.compression_rate)
        # Position -> [batch, compressed_seq_len, compression_rate]
        Position = torch.reshape(
            Position, (-1, compressed_seq_len, self.compression_rate)
        )
        # gnn_embedding: [batch, gnn_embed_dim] -> [batch, compressed_seq_len, gnn_embed_dim]
        gnn_embedding = gnn_embedding.unsqueeze(1).repeat(1, compressed_seq_len, 1)
        # src: [batch, compressed_seq_len, gnn_embed_dim + compression_rate]
        src = torch.cat((Position, gnn_embedding), dim=2)
        # compress_output: [batch, compressed_seq_len, 2*hid_dim]
        compress_output, _ = self.lstm(src)
        # [batch, compressed_seq_len, max_story * output_compression_rate]
        compress_output = self.fc_out(compress_output)
        # [batch, original_trg_seq_len, max_story]
        output = torch.reshape(
            compress_output, (-1, original_trg_seq_len, self.max_story)
        )
        return output
    
# ==============================LSTM 编码器==============================
class LSTM(nn.Module):
    def __init__(self, gnn_embed_dim, hid_dim, n_layers, dropout, compression_rate=10, max_story=9): 
        super(LSTM, self).__init__()
        assert compression_rate % 5 == 0 and compression_rate >= 5, \
            "compression_rate must be a multiple of 5 and must be bigger than 5!"
        self.gnn_embed_dim = gnn_embed_dim
        self.hid_dim = hid_dim
        self.n_layers = n_layers
        self.dropout = dropout
        self.compression_rate = compression_rate  # (必須 ≥ 10, 且為 10 的整數倍，因 src_len = 20000, trg_len = 2000)
        self.output_compression_rate = self.compression_rate
        self.max_story = max_story
        self.output_dim = max_story * self.output_compression_rate
        self.lstm = nn.LSTM(input_size = gnn_embed_dim + compression_rate,
                            hidden_size=hid_dim, num_layers=n_layers,
                            dropout=dropout, batch_first=True)
        self.fc_out = nn.Sequential( # 全連接層
            nn.Linear(hid_dim, hid_dim),  
            nn.ReLU(),
            nn.Linear(hid_dim, hid_dim),  
            nn.ReLU(),
            nn.Linear(hid_dim, self.output_dim)
        )

    def forward(self, Position, gnn_embedding):
        original_src_seq_len = int(Position.size(-1)) 
        original_trg_seq_len = original_src_seq_len 
        assert self.compression_rate % 5 == 0 and self.compression_rate >= 5 and original_src_seq_len % self.compression_rate == 0, \
            "compression_rate must be a multiple of 5 and must be bigger than 5 and original_src_seq_len is divisible by compression_rate!"
        
         # 压缩后的序列长度
        compressed_seq_len = int(original_src_seq_len / self.compression_rate)
        # Position = [batch_size, src_seq_len/compression_rate, compression_rate]
        Position = torch.reshape(Position, (-1, compressed_seq_len, self.compression_rate)) 

        # gnn_embedding = [batch_size, src_seq_len/compression_rate, gnn_embed_dim]
        gnn_embedding = gnn_embedding.unsqueeze(1).repeat(1, compressed_seq_len, 1)  # 將 GNN 嵌入擴展並重複以匹配壓縮後的序列長度
    
        # src = [batch_size, src_seq_len/compression_rate, gnn_embed_dim + compression_rate]
        src = torch.cat((Position, gnn_embedding), dim=2) # 將地震波和 GNN 嵌入在特徵維度上串接起來

        # compress_output = [batch_size, compressed_seq_len, hid_dim]
        compress_output, (hidden, cell) = self.lstm(src)
        # compress_output = [batch_size, compressed_seq_len, max_story * output_compression_rate]
        compress_output = self.fc_out(compress_output)
        # output = [batch, original_trg_seq_len, max_story]
        output = torch.reshape(compress_output, (-1, original_trg_seq_len, self.max_story))
        return output

# ============================== GCN + BiLSTM 模型 ==============================
class GCN_BiLSTM(nn.Module):
    """
    主模型: GNN-BiLSTM
    - Encoder: GCN_Encoder -> 图级 embedding
    - Decoder: BiLSTM -> 压缩 + 解码得到沿程响应
    """
    def __init__(self, gcn_encoder: GCN_Encoder, bilstm: BiLSTM, device):
        super(GCN_BiLSTM, self).__init__()
        self.GCN_Encoder = gcn_encoder
        self.BiLSTM = bilstm
        self.device = device

    def forward(self, Data):
        x = Data.x.to(self.device)
        edge_index = Data.edge_index.to(self.device)
        batch = Data.batch.to(self.device)
        Position = Data.Position.to(self.device)

        # 图编码
        gnn_embedding = self.GCN_Encoder(x, edge_index, batch)
        # 双向 LSTM 解码
        output = self.BiLSTM(Position, gnn_embedding)
        return output
    
# ==============================GCN + LSTM 模型 ==============================
class GCN_LSTM(nn.Module):
    def __init__(self, GCN_Encoder, LSTM, device):
        super(GCN_LSTM, self).__init__()
        self.GCN_Encoder = GCN_Encoder
        self.LSTM = LSTM
        self.device = device

    def forward(self, Data):
        x = Data.x.to(self.device)
        edge_index = Data.edge_index.to(self.device)
        batch = Data.batch.to(self.device)
        Position = Data.Position.to(self.device)
        
        # GNN
        # gnn_embedding = [batch_size, gnn_embed_dim]
        gnn_embedding = self.GCN_Encoder(x, edge_index, batch)

        # LSTM
        # output = [batch, original_trg_seq_len, max_story]
        output = self.LSTM(Position, gnn_embedding)

        return output
    
# ==============================纯 LSTM 模型 ==============================
class LSTM_Only(nn.Module):
    """
    纯 LSTM baseline:
    - 不用 GNN,不用 CNN,仅基于 Position 序列建模。
    - 输出 [batch, seq_len, max_story]
    """
    def __init__(self, hid_dim, n_layers, dropout,
                 compression_rate=10, max_story=9, device="cpu"):
        super(LSTM_Only, self).__init__()
        assert compression_rate % 5 == 0 and compression_rate >= 5, \
            "compression_rate must be a multiple of 5 and >= 5!"
        self.hid_dim = hid_dim
        self.n_layers = n_layers
        self.dropout = dropout
        self.compression_rate = compression_rate
        self.output_compression_rate = self.compression_rate
        self.max_story = max_story
        self.output_dim = max_story * self.output_compression_rate
        self.device = device

        self.lstm = nn.LSTM(
            input_size=compression_rate,  # 只用 Position 窗口
            hidden_size=hid_dim,
            num_layers=n_layers,
            dropout=dropout,
            batch_first=True
        )
        self.fc_out = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, self.output_dim)
        )

    def forward(self, Data):
        Position = Data.Position.to(self.device)  # [batch, seq_len]
        original_seq_len = int(Position.size(-1))
        assert original_seq_len % self.compression_rate == 0, \
            "compression_rate must divide seq_len!"

        compressed_seq_len = original_seq_len // self.compression_rate
        # [batch, compressed_seq_len, compression_rate]
        Position = torch.reshape(
            Position, (-1, compressed_seq_len, self.compression_rate)
        )

        # [batch, compressed_seq_len, hid_dim]
        out, _ = self.lstm(Position)
        # [batch, compressed_seq_len, max_story * output_compression_rate]
        out = self.fc_out(out)
        # [batch, original_seq_len, max_story]
        out = torch.reshape(out, (-1, original_seq_len, self.max_story))
        return out

# ==============================纯 MLP 模型 ==============================
class MLP_Only(nn.Module):
    """
    纯 MLP baseline:
    - 输入: 每个位置的坐标 (Position)
    - 输出: 对应位置的响应 [batch, seq_len, max_story]
    """
    def __init__(self, hidden_dim, max_story=9, device="cpu"):
        super(MLP_Only, self).__init__()
        self.device = device
        self.max_story = max_story
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, max_story)
        )

    def forward(self, Data):
        Position = Data.Position.to(self.device)  # [batch, seq_len]
        bsz, seq_len = Position.shape
        # [batch, seq_len, 1]
        x = Position.unsqueeze(-1)
        # 对最后一维做 MLP 映射 → [batch, seq_len, max_story]
        out = self.mlp(x)
        return out
    

# ==============================纯 CNN 模型 ==============================
class CNN_Encoder1D(nn.Module):
    """
    一维 CNN encoder，从 Position 序列提取全局 embedding。
    用于 CNN-LSTM / CNN-BiLSTM / CNN-MLP 这些组合。
    """
    def __init__(self, in_channels=1, base_channels=32, num_layers=3, kernel_size=5, embed_dim=128):
        super(CNN_Encoder1D, self).__init__()
        padding = kernel_size // 2
        layers = []
        c_in = in_channels
        c = base_channels
        for _ in range(num_layers):
            layers.append(nn.Conv1d(c_in, c, kernel_size, padding=padding))
            layers.append(nn.ReLU())
            c_in = c
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Linear(c, embed_dim)  # 做一次全局平均池化后线性映射到 embed_dim

    def forward(self, Position):
        # Position: [batch, seq_len]
        x = Position.unsqueeze(1)  # [batch, 1, seq_len]
        feat = self.conv(x)        # [batch, C, seq_len]
        # 全局平均池化得到 [batch, C]
        feat_pool = feat.mean(dim=-1)
        # [batch, embed_dim]
        emb = self.proj(feat_pool)
        return emb


class CNN_Only(nn.Module):
    """
    纯 CNN baseline:
    - 直接用 1D-CNN 对 Position 做卷积，输出 [batch, seq_len, max_story]
    """
    def __init__(self, in_channels=1, base_channels=32, num_layers=3,
                 kernel_size=5, max_story=9, device="cpu"):
        super(CNN_Only, self).__init__()
        self.device = device
        self.max_story = max_story
        padding = kernel_size // 2
        layers = []
        c_in = in_channels
        c = base_channels
        for _ in range(num_layers):
            layers.append(nn.Conv1d(c_in, c, kernel_size, padding=padding))
            layers.append(nn.ReLU())
            c_in = c
        self.conv = nn.Sequential(*layers)
        # 1×1 卷积映射到 max_story 维
        self.head = nn.Conv1d(c, max_story, kernel_size=1)

    def forward(self, Data):
        Position = Data.Position.to(self.device)  # [batch, seq_len]
        x = Position.unsqueeze(1)                 # [batch, 1, seq_len]
        feat = self.conv(x)                       # [batch, C, seq_len]
        out = self.head(feat)                     # [batch, max_story, seq_len]
        out = out.permute(0, 2, 1)                # [batch, seq_len, max_story]
        return out

# ==============================MLP 解码器 ==============================  
class MLPDecoder(nn.Module):
    """
    通用 MLP 解码器：
    - 输入: Position + 全局 embedding (拼在最后一维)
    - 输出: [batch, seq_len, max_story]
    """
    def __init__(self, in_dim, hidden_dim, max_story=9):
        super(MLPDecoder, self).__init__()
        self.max_story = max_story
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, max_story)
        )

    def forward(self, Position, global_embedding):
        # Position: [batch, seq_len]
        # global_embedding: [batch, embed_dim]
        bsz, seq_len = Position.shape
        pos_feat = Position.unsqueeze(-1)  # [batch, seq_len, 1]
        # [batch, 1, embed_dim] -> [batch, seq_len, embed_dim]
        global_feat = global_embedding.unsqueeze(1).repeat(1, seq_len, 1)
        x = torch.cat([pos_feat, global_feat], dim=-1)  # [batch, seq_len, 1+embed_dim]
        out = self.mlp(x)                               # [batch, seq_len, max_story]
        return out
    

# ==============================GCN + MLP 模型 ==============================
class GCN_MLP(nn.Module):
    """
    GNN-MLP 组合：
    - Encoder: GCN_Encoder -> global embedding
    - Decoder: MLPDecoder -> [Position, embedding] → 沿程响应
    """
    def __init__(self, gcn_encoder: GCN_Encoder,
                 mlp_decoder: MLPDecoder,
                 device="cpu"):
        super(GCN_MLP, self).__init__()
        self.GCN_Encoder = gcn_encoder
        self.MLPDecoder = mlp_decoder
        self.device = device

    def forward(self, Data):
        x = Data.x.to(self.device)
        edge_index = Data.edge_index.to(self.device)
        batch = Data.batch.to(self.device)
        Position = Data.Position.to(self.device)

        gnn_emb = self.GCN_Encoder(x, edge_index, batch)       # [batch, embed_dim]
        out = self.MLPDecoder(Position, gnn_emb)                # [batch, seq_len, max_story]
        return out

# ==============================CNN + MLP 模型 ==============================
class CNN_MLP(nn.Module):
    """
    CNN-MLP 组合：
    - Encoder: CNN_Encoder1D(Position) -> global embedding
    - Decoder: MLPDecoder(Position + emb) -> 沿程响应
    """
    def __init__(self, cnn_encoder: CNN_Encoder1D,
                 mlp_decoder: MLPDecoder,
                 device="cpu"):
        super(CNN_MLP, self).__init__()
        self.CNN_Encoder = cnn_encoder
        self.MLPDecoder = mlp_decoder
        self.device = device

    def forward(self, Data):
        Position = Data.Position.to(self.device)
        cnn_emb = self.CNN_Encoder(Position)     # [batch, embed_dim]
        out = self.MLPDecoder(Position, cnn_emb) # [batch, seq_len, max_story]
        return out


# ==============================CNN + LSTM 模型 ==============================
class CNN_LSTM(nn.Module):
    """
    CNN-LSTM：
    - Encoder: CNN_Encoder1D(Position) -> global embedding
    - Decoder:（你原来的）LSTM(Position, embedding)
    """
    def __init__(self, cnn_encoder: CNN_Encoder1D,
                 lstm_decoder: LSTM,
                 device="cpu"):
        super(CNN_LSTM, self).__init__()
        self.CNN_Encoder = cnn_encoder
        self.LSTM = lstm_decoder
        self.device = device

    def forward(self, Data):
        Position = Data.Position.to(self.device)
        # 这里把 Position 自己喂给 CNN 做全局 embedding
        cnn_emb = self.CNN_Encoder(Position)     # [batch, gnn_embed_dim(=cnn_embed_dim)]
        out = self.LSTM(Position, cnn_emb)       # [batch, seq_len, max_story]
        return out

# ==============================CNN + BiLSTM 模型 ============================== 
class CNN_BiLSTM(nn.Module):
    """
    CNN-BiLSTM：
    - Encoder: CNN_Encoder1D(Position) -> global embedding
    - Decoder: BiLSTM(Position, embedding)
    """
    def __init__(self, cnn_encoder: CNN_Encoder1D,
                 bilstm_decoder: BiLSTM,
                 device="cpu"):
        super(CNN_BiLSTM, self).__init__()
        self.CNN_Encoder = cnn_encoder
        self.BiLSTM = bilstm_decoder
        self.device = device

    def forward(self, Data):
        Position = Data.Position.to(self.device)
        cnn_emb = self.CNN_Encoder(Position)
        out = self.BiLSTM(Position, cnn_emb)
        return out


# ==============================纯 GCN 模型 ==============================
class GCN_Only(nn.Module):
    """
    纯 GCN baseline:
    - Encoder: GCN_Encoder -> 图级 embedding [B, gnn_embed_dim]
    - Head: 全连接 -> 展开成 [B, seq_len * max_story] -> reshape 为 [B, seq_len, max_story]
    - 不使用 Position 数值本身，只用它来获取 seq_len。
    """
    def __init__(self, gcn_encoder: GCN_Encoder,
                 gnn_embed_dim: int,
                 hidden_dim: int,
                 max_story: int,
                 device):
        super(GCN_Only, self).__init__()
        self.GCN_Encoder = gcn_encoder
        self.device = device
        self.max_story = max_story
        self.hidden_dim = hidden_dim
        self.gnn_embed_dim = gnn_embed_dim

        # 这里先不指定 seq_len，因为每个 Data 的 Position 长度可以从数据里读
        # 我们用一个两层 MLP，把 gnn_embed 映射到一个“序列向量”，然后在 forward 里按 seq_len 来 reshape
        self.fc = nn.Sequential(
            nn.Linear(gnn_embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            # 最后一层输出维度我们在 forward 里根据 seq_len 动态做，这里先占位：
            # 我们会用一个线性层把 [B, hidden_dim] -> [B, seq_len * max_story]
        )
        # 为了方便，这里再加一层“动态 head”，在 forward 里按 seq_len 临时构造
        # 也可以改成固定 seq_len，如果你的数据集所有样本的 Position 长度都是相同的。
        self.head = None  # 占位，forward 里再构建

    def _build_head_if_needed(self, seq_len: int):
        """
        根据当前样本的 seq_len 构建或更新 head 层：
        - 把 [B, hidden_dim] -> [B, seq_len * max_story]
        """
        out_dim = seq_len * self.max_story
        # 如果 head 还没建，或输出维度变了，就重建
        if (self.head is None) or (self.head.out_features != out_dim):
            self.head = nn.Linear(self.hidden_dim, out_dim).to(self.device)

    def forward(self, Data):
        x = Data.x.to(self.device)
        edge_index = Data.edge_index.to(self.device)
        batch = Data.batch.to(self.device)
        Position = Data.Position.to(self.device)  # 只用来读 seq_len

        # seq_len: 沿管长的采样点数
        seq_len = Position.size(-1)

        # 图编码: [B, gnn_embed_dim]
        gnn_embedding = self.GCN_Encoder(x, edge_index, batch)

        # MLP 提取高层特征: [B, hidden_dim]
        h = self.fc(gnn_embedding)

        # 根据 seq_len 构建 head: [B, hidden_dim] -> [B, seq_len * max_story]
        self._build_head_if_needed(seq_len)
        seq_vec = self.head(h)  # [B, seq_len * max_story]

        # reshape 成 [B, seq_len, max_story]
        output = seq_vec.view(-1, seq_len, self.max_story)

        return output

