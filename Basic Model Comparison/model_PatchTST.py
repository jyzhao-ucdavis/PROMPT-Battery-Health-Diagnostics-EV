"""
PatchTST: A Time Series Transformer with Patching Mechanism
Paper: "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers" (ICLR 2023)

Implementation for SOH Estimation Task
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PatchEmbedding(nn.Module):
    """
    将时间序列切分为patches并进行嵌入（优化版：不使用Channel Independence）
    """
    def __init__(self, seq_len, patch_len, stride, d_model, n_vars):
        """
        Args:
            seq_len: 输入序列长度 (100)
            patch_len: 每个patch的长度 (5)
            stride: patch之间的步长 (5)
            d_model: 嵌入维度 (256)
            n_vars: 变量数量 (40)
        """
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        self.n_vars = n_vars
        
        # 计算patch数量
        self.num_patches = (seq_len - patch_len) // stride + 1
        
        # 对每个patch进行线性投影：[patch_len * n_vars] -> [d_model]
        # 这样所有变量在patch level融合，而不是独立处理
        self.patch_proj = nn.Linear(patch_len * n_vars, d_model)
        
        # Positional encoding for patches
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, n_vars] e.g., [256, 100, 40]
        Returns:
            patches: [batch, num_patches, d_model]
        """
        batch_size, seq_len, n_vars = x.shape
        
        # 提取patches并融合所有变量
        # [batch, seq_len, n_vars] -> [batch, num_patches, patch_len, n_vars]
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        # [batch, num_patches, n_vars, patch_len] -> [batch, num_patches, patch_len, n_vars]
        patches = patches.permute(0, 1, 3, 2)
        # [batch, num_patches, patch_len * n_vars]
        patches = patches.reshape(batch_size, self.num_patches, -1)
        
        # 投影到嵌入空间: [batch, num_patches, patch_len * n_vars] -> [batch, num_patches, d_model]
        patches = self.patch_proj(patches)
        
        # 添加位置编码
        patches = patches + self.pos_embed
        
        return patches


class TransformerEncoderBlock(nn.Module):
    """
    标准Transformer Encoder Block
    """
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        """
        Args:
            x: [batch, num_patches, d_model]
        Returns:
            x: [batch, num_patches, d_model]
        """
        # Self-attention with residual
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm1(x + attn_out)
        
        # Feed-forward with residual
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        return x


class PatchTST(nn.Module):
    """
    PatchTST模型用于SOH估计
    """
    def __init__(self, seq_len=100, patch_len=10, stride=10, n_vars=2, 
                 d_model=128, n_heads=4, n_layers=2, d_ff=256, dropout=0.1,
                 n_soh_outputs=10):
        """
        Args:
            seq_len: 输入序列长度 (100个时间点)
            patch_len: 每个patch的长度 (10)
            stride: patch步长 (10, 无重叠)
            n_vars: 特征变量数 (2: 电压V和容量Q)
            d_model: Transformer嵌入维度 (128)
            n_heads: 注意力头数 (4)
            n_layers: Transformer层数 (2)
            d_ff: 前馈网络维度 (256)
            dropout: Dropout率 (0.1)
            n_soh_outputs: SOH输出数量 (10个周期)
        """
        super().__init__()
        self.seq_len = seq_len
        self.n_vars = n_vars
        self.d_model = d_model
        
        # Patch embedding
        self.patch_embedding = PatchEmbedding(seq_len, patch_len, stride, d_model, n_vars)
        self.num_patches = self.patch_embedding.num_patches
        
        # Transformer encoder layers
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        # Output projection heads (优化版)
        # 使用global pooling后的特征 [batch, d_model]
        
        # SOH预测头: [d_model] -> [n_soh_outputs]
        self.soh_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_soh_outputs)
        )
        
        # RUL预测头: 从SOH值预测RUL
        self.rul_head = nn.Sequential(
            nn.Linear(n_soh_outputs, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, n_vars] e.g., [256, 100, 40]
        Returns:
            rul: [batch, 1]
            soh: [batch, n_soh_outputs]
        """
        batch_size = x.shape[0]
        
        # 1. Patch embedding: [batch, seq_len, n_vars] -> [batch, num_patches, d_model]
        x = self.patch_embedding(x)
        
        # 2. Transformer encoding: [batch, num_patches, d_model]
        for layer in self.encoder_layers:
            x = layer(x)
        
        # 3. Global average pooling: [batch, num_patches, d_model] -> [batch, d_model]
        x = x.mean(dim=1)
        
        # 4. SOH prediction: [batch, d_model] -> [batch, n_soh_outputs]
        soh = self.soh_head(x)
        
        # 5. RUL prediction from SOH: [batch, n_soh_outputs] -> [batch, 1]
        rul = self.rul_head(soh)
        
        return rul, soh
    
    def get_num_params(self):
        """返回模型参数量"""
        return sum(p.numel() for p in self.parameters())
    
    def get_trainable_params(self):
        """返回可训练参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class PatchTST_Baseline(nn.Module):
    """
    PatchTST的简化版本，用于快速测试
    """
    def __init__(self, seq_len=100, n_vars=2, d_model=64, n_heads=2, n_layers=1):
        super().__init__()
        self.model = PatchTST(
            seq_len=seq_len,
            patch_len=10,
            stride=10,
            n_vars=n_vars,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_model * 2,
            dropout=0.1
        )
    
    def forward(self, x):
        return self.model(x)


def reshape_input_for_patchtst(x):
    """
    将现有数据格式转换为PatchTST期望的格式
    
    Args:
        x: [batch, n_vars, seq_len, 1] 或其他格式
    Returns:
        x: [batch, seq_len, n_vars]
    """
    if x.dim() == 4:
        # [batch, n_vars, seq_len, 1] -> [batch, seq_len, n_vars]
        x = x.squeeze(-1).permute(0, 2, 1)
    elif x.dim() == 3:
        # [batch, n_vars, seq_len] -> [batch, seq_len, n_vars]
        x = x.permute(0, 2, 1)
    return x


if __name__ == '__main__':
    print("="*60)
    print("Testing PatchTST Model")
    print("="*60)
    
    # 模型配置
    batch_size = 256
    seq_len = 100
    n_vars = 2
    
    # 创建模型
    model = PatchTST(
        seq_len=seq_len,
        patch_len=10,
        stride=10,
        n_vars=n_vars,
        d_model=128,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        dropout=0.1,
        n_soh_outputs=10
    )
    
    # 测试数据 - PatchTST期望格式
    x = torch.randn(batch_size, seq_len, n_vars)
    print(f"\nInput shape: {x.shape}")
    
    # 前向传播
    rul, soh = model(x)
    print(f"RUL shape: {rul.shape}")  # [256, 1]
    print(f"SOH shape: {soh.shape}")  # [256, 10]
    
    # 检查输出维度
    assert rul.shape == (batch_size, 1), f"Expected RUL shape ({batch_size}, 1), got {rul.shape}"
    assert soh.shape == (batch_size, 10), f"Expected SOH shape ({batch_size}, 10), got {soh.shape}"
    
    # 模型统计
    total_params = model.get_num_params()
    trainable_params = model.get_trainable_params()
    print(f"\n{'='*60}")
    print(f"Model Statistics")
    print(f"{'='*60}")
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Model Size: {total_params * 4 / (1024**2):.2f} MB (fp32)")
    
    # 测试reshape函数
    print(f"\n{'='*60}")
    print(f"Testing Input Reshape Function")
    print(f"{'='*60}")
    
    # 测试不同输入格式
    x_4d = torch.randn(batch_size, n_vars, seq_len, 1)
    print(f"Input 4D shape: {x_4d.shape}")
    x_reshaped = reshape_input_for_patchtst(x_4d)
    print(f"Reshaped to: {x_reshaped.shape}")
    assert x_reshaped.shape == (batch_size, seq_len, n_vars)
    
    x_3d = torch.randn(batch_size, n_vars, seq_len)
    print(f"\nInput 3D shape: {x_3d.shape}")
    x_reshaped = reshape_input_for_patchtst(x_3d)
    print(f"Reshaped to: {x_reshaped.shape}")
    assert x_reshaped.shape == (batch_size, seq_len, n_vars)
    
    # 使用CUDA测试
    if torch.cuda.is_available():
        print(f"\n{'='*60}")
        print(f"Testing on CUDA")
        print(f"{'='*60}")
        model = model.cuda()
        x = torch.randn(batch_size, seq_len, n_vars).cuda()
        rul, soh = model(x)
        print(f"✓ CUDA test passed")
        print(f"  RUL shape: {rul.shape}")
        print(f"  SOH shape: {soh.shape}")
    
    print(f"\n{'='*60}")
    print("✓ All tests passed!")
    print(f"{'='*60}")
