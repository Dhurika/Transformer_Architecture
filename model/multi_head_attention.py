import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)

        self.fc_out = nn.Linear(d_model, d_model)

    def forward(self, x):
        print("\nInput shape:", x.shape)
        batch_size = x.shape[0]
        seq_len = x.shape[1]

        # 1️⃣ Linear projections
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)
        print("Q after projection:", Q.shape)
        print("K after projection:", K.shape)
        print("V after projection:", V.shape)

        # 2️⃣ Split into heads
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim)

        # move heads dimension
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        print("Q shape:", Q.shape)   # [batch, heads, seq_len, head_dim]

        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1))
        print("Attention scores shape:", scores.shape)
        # Scale scores
        scores = scores / math.sqrt(self.head_dim)
        # Softmax
        attention_weights = torch.softmax(scores, dim=-1)
        # Multiply with V
        attention_output = torch.matmul(attention_weights, V)
        print("Attention output per head:", attention_output.shape)
        # Concatenate heads
        attention_output = attention_output.transpose(1, 2)
        attention_output = attention_output.contiguous().view(
            batch_size, seq_len, self.d_model
        )
        print("After concatenation:", attention_output.shape)
        #Final linear layer
        output = self.fc_out(attention_output)
        print("Output shape:", output.shape)
        return output