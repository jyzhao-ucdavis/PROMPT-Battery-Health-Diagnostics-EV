"""
Physics-Informed Neural Network (PINN) for SOH Estimation
Based on LSTM architecture with physical constraints
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BidirectionalLSTM(nn.Module):
    """
    LSTM layer with optional dropout
    """
    def __init__(self, nIn, nHidden, nOut, dropout):
        super(BidirectionalLSTM, self).__init__()
        """
        Args:
            nIn (int): The number of input units
            nHidden (int): The number of hidden units
            nOut (int): The number of output units
            dropout (bool): Whether to use dropout
        """
        # LSTM层：将输入维度 nIn 映射到隐藏状态维度 nHidden
        self.rnn = nn.LSTM(nIn, nHidden, bidirectional=False, batch_first=True)

        # 线性层：将LSTM的输出维度 nHidden 映射到输出维度 nOut
        self.embedding = nn.Linear(nHidden, nOut)

        # 配置dropout层
        if dropout:
            self.dropout = nn.Dropout(p=0.2)
        else:
            self.dropout = None

    def forward(self, input):
        recurrent, _ = self.rnn(input)  # LSTM处理
        b, T, h = recurrent.size()

        # 应用dropout（如果启用）
        if self.dropout:
            recurrent = self.dropout(recurrent)

        output = self.embedding(recurrent.reshape(b * T, h))
        output = output.contiguous().view(b, T, -1)

        return output


class PINN_LSTM(nn.Module):
    """
    Physics-Informed Neural Network based on LSTM
    
    Incorporates physical constraints:
    1. Monotonic degradation: dSOH/dt ≤ 0
    2. Exponential decay model: SOH(t) = exp(-k * t^z)
    """
    def __init__(self, ni, nh, no, n_rnn=2, dropout=False, sigmoid=False):
        """
        Args:
            ni (int): The number of input units (features)
            nh (int): The number of hidden units
            no (int): The number of output units (10 SOH values)
            n_rnn (int): Number of LSTM layers
            dropout (bool): Whether to use dropout
            sigmoid (bool): Whether to use sigmoid for RUL output
        """
        super(PINN_LSTM, self).__init__()
        self.sigmoid = sigmoid

        # LSTM backbone (same as baseline LSTM model)
        self.rnn = nn.Sequential(
            BidirectionalLSTM(ni, nh, nh, dropout),
            BidirectionalLSTM(nh, nh, no, dropout)
        )

        # Output layers - note: output from rnn is [batch, seq_len, no]
        # We need to reshape to [batch, seq_len*no] before soh layer
        self.rul = nn.Linear(no, 1)  # Changed from 10 to no
        # For soh, we flatten seq_len dimension
        # Assuming seq_len=10 and no=10, we get 10*10=100 features after mean pooling

        # ===== Physics-informed parameters (learnable) =====
        # Degradation rate coefficient
        self.k = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))
        # Degradation exponent
        self.z = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(self, input, timesteps=None):
        """
        Forward pass with physics-informed predictions
        
        Args:
            input: Input features [batch, seq_len, features]
            timesteps: Normalized cycle time [batch] (optional, for physics loss)
        
        Returns:
            rul: Remaining useful life [batch, 1]
            soh: State of health [batch, seq_len]
            soh_physics: Physics-based SOH prediction [batch, 1] (if timesteps provided)
        """
        # Neural network prediction
        output = self.rnn(input)  # [batch, seq_len, no] e.g., [256, 10, 10]
        
        # Reshape: from [batch, seq_len, no] to [batch*seq_len, no]
        b, seq_len, no = output.size()
        output_flat = output.reshape(b * seq_len, no)  # [batch*seq_len, no]
        
        # Apply RUL layer to each timestep
        rul_flat = self.rul(output_flat)  # [batch*seq_len, 1]
        
        # Reshape back and take mean over seq_len
        rul = rul_flat.view(b, seq_len, 1).mean(dim=1)  # [batch, 1]
        
        if self.sigmoid:
            rul = F.sigmoid(rul)
        
        # For SOH, we want output at each timestep
        # Take the output values directly as SOH predictions
        soh = output.mean(dim=1)  # [batch, no] - average over sequence length

        # Physics-based prediction (if timesteps provided)
        if timesteps is not None:
            soh_physics = self.physics_model(timesteps)
            return rul, soh, soh_physics
        else:
            return rul, soh

    def physics_model(self, timesteps):
        """
        Physics-based capacity degradation model
        
        SOH(t) = exp(-k * t^z)
        
        Args:
            timesteps: Normalized cycle time [batch]
        
        Returns:
            soh_physics: Physics-predicted SOH [batch, 1]
        """
        # Ensure positive parameters
        k = F.softplus(self.k)
        z = F.softplus(self.z)
        
        # Exponential decay model
        t = timesteps.unsqueeze(1)  # [batch, 1]
        soh_physics = torch.exp(-k * torch.pow(t, z))
        
        return soh_physics

    def get_physics_params(self):
        """
        Get current physics parameters
        
        Returns:
            dict: Dictionary of physics parameters
        """
        return {
            'k': F.softplus(self.k).item(),
            'z': F.softplus(self.z).item()
        }


def compute_physics_loss(soh_pred, timesteps, model, lambda_mono=1.0, lambda_decay=1.0):
    """
    Calculate physics-informed loss
    
    Args:
        soh_pred: Predicted SOH from neural network [batch, 10]
        timesteps: Normalized cycle time [batch]
        model: PINN model instance
        lambda_mono: Weight for monotonic constraint
        lambda_decay: Weight for decay model constraint
    
    Returns:
        physics_loss: Combined physics loss
        loss_dict: Dictionary of individual loss components
    """
    # ===== Constraint 1: Monotonic degradation =====
    # SOH should decrease over time: SOH[t+1] <= SOH[t]
    if soh_pred.dim() > 1 and soh_pred.size(1) > 1:
        diff_soh = soh_pred[:, 1:] - soh_pred[:, :-1]  # [batch, 9]
        # Penalize positive differences (increasing SOH)
        monotonic_loss = F.relu(diff_soh).mean()
    else:
        monotonic_loss = torch.tensor(0.0, device=soh_pred.device)
    
    # ===== Constraint 2: Exponential decay model =====
    # Neural network prediction should align with physics model
    soh_physics = model.physics_model(timesteps)  # [batch, 1]
    
    # Compare with the first predicted SOH value
    if soh_pred.dim() > 1:
        soh_first = soh_pred[:, 0:1]  # [batch, 1]
    else:
        soh_first = soh_pred.unsqueeze(1)  # [batch, 1]
    
    decay_loss = F.mse_loss(soh_first, soh_physics)
    
    # ===== Combined physics loss =====
    physics_loss = lambda_mono * monotonic_loss + lambda_decay * decay_loss
    
    loss_dict = {
        'monotonic_loss': monotonic_loss.item(),
        'decay_loss': decay_loss.item(),
        'total_physics_loss': physics_loss.item()
    }
    
    return physics_loss, loss_dict


if __name__ == '__main__':
    # Test the PINN model
    print("Testing PINN-LSTM model...")
    
    # Model configuration (same as baseline LSTM)
    ni = 400  # Input features (100 time points * 4 channels)
    nh = 128  # Hidden units
    no = 10   # Output SOH values
    
    model = PINN_LSTM(ni=ni, nh=nh, no=no, dropout=True, sigmoid=True).cuda()
    
    # Test data
    batch_size = 256
    seq_len = 10
    fake_data = torch.randn(batch_size, seq_len, ni).cuda()
    fake_timesteps = torch.rand(batch_size).cuda()  # Normalized time [0, 1]
    
    print(f"Input shape: {fake_data.shape}")
    
    # Forward pass without physics
    rul, soh = model(fake_data)
    print(f"Without timesteps - RUL shape: {rul.shape}, SOH shape: {soh.shape}")
    assert rul.shape == (batch_size, 1), f"Expected RUL shape (256, 1), got {rul.shape}"
    assert soh.shape == (batch_size, no), f"Expected SOH shape (256, {no}), got {soh.shape}"
    
    # Forward pass with physics
    rul, soh, soh_physics = model(fake_data, fake_timesteps)
    print(f"With timesteps - RUL shape: {rul.shape}, SOH shape: {soh.shape}, SOH_physics shape: {soh_physics.shape}")
    assert soh_physics.shape == (batch_size, 1), f"Expected physics shape (256, 1), got {soh_physics.shape}"
    
    # Test physics loss
    physics_loss, loss_dict = compute_physics_loss(soh, fake_timesteps, model)
    print(f"\nPhysics loss: {physics_loss.item():.4f}")
    print(f"Loss components: {loss_dict}")
    
    # Check physics parameters
    params = model.get_physics_params()
    print(f"\nLearned physics parameters:")
    print(f"  k (decay rate): {params['k']:.6f}")
    print(f"  z (decay exponent): {params['z']:.6f}")
    
    print("\n✓ PINN model test passed!")
