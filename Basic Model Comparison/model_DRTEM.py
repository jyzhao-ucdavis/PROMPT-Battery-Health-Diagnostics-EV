# -*- coding: utf-8 -*-
"""DRTEM-inspired adaptation for the existing LFP baseline interface.
Reference: Yang et al., Energy 328 (2025), 136572.
DOI: 10.1016/j.energy.2025.136572.
The exact original topology and hyperparameters have not been verified.
"""
import torch
from torch import nn


class DilatedResidualBlock(nn.Module):
    """Parallel multi-scale temporal convolutions with a gated residual."""

    def __init__(self, channels):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel_size=3,
                      dilation=d, padding=d)
            for d in (1, 2, 4)
        ])
        self.fusion = nn.Conv1d(3 * channels, channels, kernel_size=1)
        self.gate = nn.Conv1d(2 * channels, channels, kernel_size=1)
        self.ac = nn.ReLU()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        # x: [B, 10, C]; convolutions along the cycle axis.
        z = x.transpose(1, 2).contiguous()
        h = torch.cat([self.ac(conv(z)) for conv in self.branches], dim=1)
        h = self.fusion(h)
        g = torch.sigmoid(self.gate(torch.cat([z, h], dim=1)))
        return self.norm((z + g * h).transpose(1, 2))


class Model_single_branch(nn.Module):
    def __init__(self, input_height, input_channels, dense1_units, dense2_units):
        super(Model_single_branch, self).__init__()

        # Embed each charging curve independently.
        self.embedding = nn.Linear(input_height * input_channels, dense1_units)
        self.ac_11 = nn.ReLU()
        self.input_proj = (nn.Identity() if dense1_units == dense2_units
                           else nn.Linear(dense1_units, dense2_units))

        # DRTEM-inspired feature extraction and temporal encoding.
        self.temporal_encoder = DilatedResidualBlock(dense2_units)
        self.position = nn.Parameter(torch.empty(1, 10, dense2_units))
        nn.init.normal_(self.position, mean=0.0, std=0.02)
        self.temporal_gate = nn.Linear(dense2_units, dense2_units)
        self.attention = nn.MultiheadAttention(
            embed_dim=dense2_units, num_heads=4,
            dropout=0.1, batch_first=True
        )
        self.norm = nn.LayerNorm(dense2_units)

        # Existing common2.py expects both outputs. SOH is the evaluation target.
        self.dense_soh = nn.Linear(dense2_units, 1)
        self.dense_rul = nn.Linear(10, 1)
        self.ac = nn.Sigmoid()

    def forward(self, x):
        # [B, 4, 100, 10] -> [B, 10, 400]
        x = x.permute(0, 3, 2, 1).contiguous()
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = self.input_proj(self.ac_11(self.embedding(x)))
        # [B, 10, 64]
        x = self.temporal_encoder(x)
        x = x + torch.sigmoid(self.temporal_gate(x)) * self.position
        attn, _ = self.attention(x, x, x, need_weights=False)
        x = self.norm(x + attn)
        # [B, 10], [B, 1]
        soh = self.dense_soh(x).squeeze(-1)
        rul = self.ac(self.dense_rul(soh))
        return rul, soh


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Model_single_branch(100, 4, 64, 64).to(device)
    fake_data = torch.randn(256, 4, 100, 10, device=device)
    rul, soh = model(fake_data)
    print(soh.shape, rul.shape)
    assert soh.shape == (256, 10)
    assert rul.shape == (256, 1)
