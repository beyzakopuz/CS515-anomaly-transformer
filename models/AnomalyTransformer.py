"""
models/AnomalyTransformer.py
=============================
Official Anomaly Transformer model.
Source: https://github.com/thuml/Anomaly-Transformer

No changes to architecture. Only relative imports adjusted for
our project structure.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attn  import AnomalyAttention, AttentionLayer
from .embed import DataEmbedding


class EncoderLayer(nn.Module):
    """
    Single encoder block consisting of:
    - anomaly attention
    - feed-forward projection
    - residual connections
    - layer normalization
    """
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention  = attention
        self.conv1      = nn.Conv1d(in_channels=d_model, out_channels=d_ff,    kernel_size=1)
        self.conv2      = nn.Conv1d(in_channels=d_ff,    out_channels=d_model, kernel_size=1)
        self.norm1      = nn.LayerNorm(d_model)
        self.norm2      = nn.LayerNorm(d_model)
        self.dropout    = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        """
        Apply anomaly attention and feed-forward transformations.
        """
        # Compute series-association and prior-association
        new_x, attn, mask, sigma = self.attention(x, x, x, attn_mask=attn_mask)
        # Residual connection after anomaly attention
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)
        # Position-wise feed-forward projection
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attn, mask, sigma


class Encoder(nn.Module):
    """
    Stack of anomaly attention encoder layers.
    """
    def __init__(self, attn_layers, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm        = norm_layer

    def forward(self, x, attn_mask=None):
        """
        Pass embedded sequences through stacked encoder layers.
        """
        # Store association representations from all encoder layers
        series_list, prior_list, sigma_list = [], [], []

        # Sequentially apply anomaly attention encoder blocks
        for attn_layer in self.attn_layers:
            x, series, prior, sigma = attn_layer(x, attn_mask=attn_mask)
            series_list.append(series)
            prior_list.append(prior)
            sigma_list.append(sigma)

        # Final encoder normalization
        if self.norm is not None:
            x = self.norm(x)
        return x, series_list, prior_list, sigma_list


class AnomalyTransformer(nn.Module):
    """
    Anomaly Transformer architecture for multivariate
    time series anomaly detection.
    """
    def __init__(self, win_size, enc_in, c_out, d_model=512, n_heads=8,
                 e_layers=3, d_ff=512, dropout=0.0, activation='gelu',
                 output_attention=True):
        super(AnomalyTransformer, self).__init__()
        self.output_attention = output_attention

        # Embed raw multivariate time series into latent representations
        self.embedding = DataEmbedding(enc_in, d_model, dropout)

        # Stack anomaly attention encoder layers
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        AnomalyAttention(win_size, False,
                                         attention_dropout=dropout,
                                         output_attention=output_attention),
                        d_model, n_heads
                    ),
                    d_model, d_ff, dropout=dropout, activation=activation
                )
                for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model)
        )

        # Reconstruct original feature space
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, x):
        """
        Forward pass through embedding, encoder, and reconstruction stages.
        """
        enc_out = self.embedding(x)  # Generate latent sequence embeddings
        enc_out, series, prior, sigmas = self.encoder(enc_out)  # Learn temporal associations using anomaly attention
        enc_out = self.projection(enc_out)  # Project latent representations back to input space
        # Return association representations for anomaly scoring
        if self.output_attention:
            return enc_out, series, prior, sigmas
        else:
            return enc_out
