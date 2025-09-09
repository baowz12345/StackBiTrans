import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


cnnoutsize = 64
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.2, max_len=52):  # max_len 为41
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)



class EmbeddingLayer(nn.Module):
    def __init__(self, vocab_size, d_model):
        super(EmbeddingLayer, self).__init__()
        self.src_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = PositionalEncoding(d_model)
        self.conv1d = nn.Conv1d(in_channels=d_model, out_channels=cnnoutsize, kernel_size=1)
        self.dropout_cnn = nn.Dropout(0.3)
        self.bilstm = nn.LSTM(input_size=cnnoutsize, hidden_size=cnnoutsize, batch_first=True, bidirectional=True)
        #self.bilstm = nn.LSTM(input_size=64, hidden_size=hidden_size, batch_first=True, bidirectional=True)

    def forward(self, input_ids):
        x = self.src_emb(input_ids)
        x = self.pos_emb(x.transpose(0, 1)).transpose(0, 1)
        x = x.transpose(1, 2)  # (batch_size, input_size, max_time_steps) for Conv1d
        x = F.relu(self.conv1d(x))  # Apply 1D convolution
        x = x.transpose(1, 2)  # (batch_size, max_time_steps, 64) back to LSTM format
        x = self.dropout_cnn(x)
        gru_output, _ = self.bilstm(x)
        return gru_output
    #imputshape: torch.Size([64, 51])batch_size,max_len
    #outputshape torch.Size([64, 51, 256])batch_size,max_len,d_model



class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.3):
        super(TransformerBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_output, _ = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.ff(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x

class PTMWithCLAttention(nn.Module):
    def __init__(self, vocab_size, d_model, d_ff, n_layers, n_heads,  max_len=41):
        super(PTMWithCLAttention, self).__init__()

        self.emb = EmbeddingLayer(vocab_size, d_model)
        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(cnnoutsize*2, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc_output = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.Dropout(0.6),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Softmax(dim=1)
        )

    def forward(self, input_ids):

        emb_out = self.emb(input_ids)
        trans_out = self.transformer_blocks(emb_out)
        pooled_output = self.pool(trans_out.transpose(1, 2)).squeeze(-1)
        logits = self.fc_output(pooled_output)
        return logits