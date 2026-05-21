"""
models/attn.py
==============
Official Anomaly Transformer attention mechanism.
Source: https://github.com/thuml/Anomaly-Transformer

Only change from original: removed hardcoded .cuda() calls so the
code works on CPU as well as GPU.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from math import sqrt


class AnomalyAttention(nn.Module):
    """
    Anomaly Attention mechanism proposed in the paper.

    Learns:
    - series-association from self-attention
    - prior-association using Gaussian kernels
    """
    def __init__(self, win_size, mask_flag=True, scale=None,
                 attention_dropout=0.0, output_attention=False):
        super(AnomalyAttention, self).__init__()
        self.scale            = scale  # Attention scaling factor
        self.mask_flag        = mask_flag
        self.output_attention = output_attention
        self.dropout          = nn.Dropout(attention_dropout)
        self.win_size         = win_size

        # Distance matrix precomputed — moved to correct device in forward()
        # Original used .cuda() here; we register as buffer instead so it
        # automatically moves with model.to(device)
        distances = torch.zeros((win_size, win_size))

        # Compute temporal distance matrix
        for i in range(win_size):
            for j in range(win_size):
                distances[i][j] = abs(i - j)
        self.register_buffer('distances', distances)

    def forward(self, queries, keys, values, sigma, attn_mask):  # attn_mask is kept for compatibility with standard Transformer interfaces
        """
        Compute anomaly attention outputs and association distributions.
        """
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)
        # Compute self-attention similarity scores
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        # Apply scaled dot-product attention
        attn   = scale * scores

        # Transform learned sigma values for Gaussian prior computation
        sigma = sigma.transpose(1, 2)                            # B L H → B H L
        window_size = attn.shape[-1]
        # Constrain sigma values to positive range
        sigma = torch.sigmoid(sigma * 5) + 1e-5
        sigma = torch.pow(3, sigma) - 1
        # Expand sigma across temporal dimensions
        sigma = sigma.unsqueeze(-1).repeat(1, 1, 1, window_size) # B H L L

        # Construct Gaussian prior-association distribution
        prior = self.distances.unsqueeze(0).unsqueeze(0).repeat(
            sigma.shape[0], sigma.shape[1], 1, 1
        )
        # Gaussian kernel over temporal distances
        prior = (1.0 / (math.sqrt(2 * math.pi) * sigma) *
                 torch.exp(-prior ** 2 / 2 / (sigma ** 2)))
        # Series-association learned through self-attention
        series = self.dropout(torch.softmax(attn, dim=-1))
        # Aggregate value representations using learned associations
        V      = torch.einsum("bhls,bshd->blhd", series, values)

        # Return association representations for anomaly scoring
        if self.output_attention:
            return (V.contiguous(), series, prior, sigma)
        else:
            return (V.contiguous(), None)


class AttentionLayer(nn.Module):
    """
    Multi-head projection layer for anomaly attention.
    """
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super(AttentionLayer, self).__init__()
        d_keys   = d_keys   or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.norm             = nn.LayerNorm(d_model)
        self.inner_attention  = attention
        self.query_projection = nn.Linear(d_model, d_keys   * n_heads)  # Linear projections for multi-head attention
        self.key_projection   = nn.Linear(d_model, d_keys   * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.sigma_projection = nn.Linear(d_model, n_heads)             # Learn Gaussian prior scaling parameters
        self.out_projection   = nn.Linear(d_values * n_heads, d_model)
        self.n_heads          = n_heads

    def forward(self, queries, keys, values, attn_mask):
        """
        Project inputs into multi-head anomaly attention space.
        """
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        x = queries

        # Generate multi-head query, key, and value representations
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys    = self.key_projection(keys).view(B, S, H, -1)
        values  = self.value_projection(values).view(B, S, H, -1)
        sigma   = self.sigma_projection(x).view(B, L, H)   # Generate adaptive Gaussian prior parameters

        # Apply anomaly attention mechanism
        out, series, prior, sigma = self.inner_attention(
            queries, keys, values, sigma, attn_mask
        )
        # Merge multi-head outputs
        out = out.view(B, L, -1)
        return self.out_projection(out), series, prior, sigma
