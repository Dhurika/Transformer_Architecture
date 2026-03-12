import torch
import torch.nn as nn
from model.multi_head_attention import MultiHeadAttention

# MultiHeadAttention
# ↓
# Add + Norm
# ↓
# Feed Forward
# ↓
# Add + Norm

class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff=512):
        super().__init__()

        self.attention = MultiHeadAttention(d_model, num_heads)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        # Multi-head attention
        attn_output = self.attention(x)
        # Add + Norm
        x = self.norm1(x + attn_output)
        # Feed Forward
        ff_output = self.feed_forward(x)
        # Add + Norm
        output = self.norm2(x + ff_output)
        return output