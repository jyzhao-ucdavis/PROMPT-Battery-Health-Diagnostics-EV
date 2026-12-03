import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x


class convReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, stride, padding, bn=False):
        super(convReLU, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, (kernel, 1), (stride, 1), (padding, 0))
        self.isbn = bn
        if self.isbn:
            self.bn = nn.BatchNorm2d(out_ch)
        self.ac = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        if self.isbn:
            x = self.bn(x)
        x = self.ac(x)
        return x


class Model_with_same_input(nn.Module):
    def __init__(self):
        super(Model_with_same_input, self).__init__()
        self.convBlock1 = convReLU(in_ch=4, out_ch=8, kernel=3, stride=2, padding=0)
        self.pool1 = nn.MaxPool2d((2, 1), (2, 1))
        self.convBlock2 = convReLU(in_ch=8, out_ch=16, kernel=3, stride=2, padding=0)
        self.pool2 = nn.MaxPool2d((2, 1), (2, 1))
        self.convBlock3 = convReLU(in_ch=16, out_ch=256, kernel=3, stride=2, padding=0)
        self.pool3 = nn.MaxPool2d((2, 1), (2, 1))

        # Transformer编码器部分
        self.pos_encoder = PositionalEncoding(d_model=256, max_len=10)
        encoder_layer = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=256, dropout=0.2, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Transformer解码器部分
        decoder_layer = nn.TransformerDecoderLayer(d_model=256, nhead=4, dim_feedforward=256, dropout=0.2, batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=1)

        self.dense_soh = nn.Linear(256, 1)
        self.dense_rul = nn.Linear(10, 1)
        self.ac = nn.Sigmoid()

    def forward(self, x_encoder, x_decoder):
        # 编码器部分
        x_encoder = self.convBlock1(x_encoder)
        x_encoder = self.pool1(x_encoder)
        x_encoder = self.convBlock2(x_encoder)
        x_encoder = self.pool2(x_encoder)
        x_encoder = self.convBlock3(x_encoder)
        x_encoder = self.pool3(x_encoder)  # [B, 64, 1, 10]

        # 去掉第三个维度并调整顺序为 [batch_size, sequence_length, feature_dim]
        x_encoder = x_encoder.squeeze(2)  # [B, 64, 10]
        x_encoder = x_encoder.permute(0, 2, 1)  # [B, 10, 64]

        # Transformer编码器部分
        x_encoder = self.pos_encoder(x_encoder)
        x_memory = self.transformer_encoder(x_encoder)  # [B, 10, 64]

        # 解码器部分，使用相同的x作为输入
        x_decoder = self.convBlock1(x_decoder)
        x_decoder = self.pool1(x_decoder)
        x_decoder = self.convBlock2(x_decoder)
        x_decoder = self.pool2(x_decoder)
        x_decoder = self.convBlock3(x_decoder)
        x_decoder = self.pool3(x_decoder)  # [B, 64, 1, 10]

        x_decoder = x_decoder.squeeze(2)  # [B, 64, 10]
        x_decoder = x_decoder.permute(0, 2, 1)  # [B, 10, 64]

        # Transformer解码器部分
        x_decoder = self.pos_encoder(x_decoder)
        x_decoder = self.transformer_decoder(x_decoder, x_memory)  # [B, 10, 64]

        # 计算SOH和RUL
        soh = self.dense_soh(x_decoder).squeeze(2)  # [B, 10]
        rul = self.ac(self.dense_rul(soh))  # [B, 1]

        return rul, soh


if __name__ == '__main__':
    model_test = Model_with_same_input()
    fake_data = torch.randn([256, 4, 100, 10])  # 模拟输入数据
    rul, soh = model_test(fake_data, fake_data)
    print(soh.shape, rul.shape)
