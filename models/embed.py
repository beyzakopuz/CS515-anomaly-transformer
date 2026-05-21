"""
models/embed.py
================
Embedding layers used in the Anomaly Transformer.

Includes:
- positional embeddings
- token embeddings
- combined data embeddings
"""

import torch
import torch.nn as nn
import math


class PositionalEmbedding(nn.Module):
    """
    Sinusoidal positional encoding for temporal order information.
    """
    def __init__(self, d_model, max_len=5000):
        """
        Precompute sinusoidal positional embeddings.
        """
        super(PositionalEmbedding, self).__init__()
        # Initialize positional encoding matrix
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        # Temporal positions for sinusoidal encoding
        position = torch.arange(0, max_len).float().unsqueeze(1)
        # Frequency scaling factors for sinusoidal embeddings
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        # Apply sinusoidal positional encoding
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        # Store positional encodings as non-trainable buffer
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Return positional embeddings matching the input sequence length.
        """
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    """
    Convolution-based embedding for multivariate time series inputs.
    """
    def __init__(self, c_in, d_model):
        """
        Project raw input features into latent embedding space.
        """
        super(TokenEmbedding, self).__init__()
        # Version-dependent padding behavior for Conv1d
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        # Circular convolution captures local temporal patterns
        self.tokenConv = nn.Conv1d(
            in_channels=c_in, out_channels=d_model,
            kernel_size=3, padding=padding, padding_mode='circular', bias=False
        )
        # Initialize convolution weights
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        """
        Generate token-level embeddings from input sequences.
        """
        # Rearrange dimensions for Conv1d processing
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class DataEmbedding(nn.Module):
    """
    Combine token embeddings and positional embeddings.
    """
    def __init__(self, c_in, d_model, dropout=0.0):
        """
        Initialize embedding layers for temporal sequence representation.
        """
        super(DataEmbedding, self).__init__()
        # Learn feature-level temporal representations
        self.value_embedding    = TokenEmbedding(c_in=c_in, d_model=d_model)
        # Encode temporal order information
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout            = nn.Dropout(p=dropout)

    def forward(self, x):
        """
        Combine value embeddings with positional embeddings.
        """
        # Combine feature embeddings with temporal positional encodings
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)
