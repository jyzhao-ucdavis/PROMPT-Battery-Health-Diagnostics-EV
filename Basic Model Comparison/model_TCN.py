import torch
from torch import nn


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation, padding, dropout=0.2,
                 activation=nn.ReLU(), use_skip_connections=True, use_batch_norm=False):
        super(TemporalBlock, self).__init__()

        self.use_skip_connections = use_skip_connections

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                               dilation=dilation)
        self.ac1 = activation
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding,
                               dilation=dilation)
        self.ac2 = activation
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1, self.ac1, self.dropout1,
            self.conv2, self.ac2, self.dropout2
        )

        if use_batch_norm:
            self.bn = nn.BatchNorm1d(out_channels)
        else:
            self.bn = None

        # 如果输入和输出通道不匹配，或输入序列长度与输出序列长度不匹配，使用1x1卷积
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.ac = activation

    def forward(self, x):
        out = self.net(x)
        if self.bn:
            out = self.bn(out)
        # 检查跳跃连接的维度是否匹配，如果不匹配，使用 downsample 调整
        res = x if self.downsample is None else self.downsample(x)
        if out.shape[-1] != res.shape[-1]:
            diff = res.shape[-1] - out.shape[-1]
            out = nn.functional.pad(out, (0, diff))  # 补齐维度
        if self.use_skip_connections:
            return self.ac(out + res)
        else:
            return self.ac(out)


class TCN(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.2, dilations=[1, 2, 4],
                 use_skip_connections=True, use_batch_norm=False, activation=nn.ReLU()):
        super(TCN, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = dilations[i] if i < len(dilations) else dilations[-1]
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=2 if i < 3 else 1, dilation=dilation_size,
                                     padding=(kernel_size - 1) * dilation_size, dropout=dropout,
                                     activation=activation, use_skip_connections=use_skip_connections,
                                     use_batch_norm=use_batch_norm)]
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class Model_TCN_only(nn.Module):
    def __init__(self, nb_filters=32, kernel_size=3, dilations=[1, 1, 2], dropout_rate=0.2, activation=nn.ReLU(),
                 use_skip_connections=True, use_batch_norm=False):
        super(Model_TCN_only, self).__init__()

        # 使用 TCN 网络，保留原本卷积的参数
        self.tcn = TCN(num_inputs=40, num_channels=[8, 16, nb_filters, nb_filters], kernel_size=kernel_size, dropout=dropout_rate,
                       dilations=dilations, use_skip_connections=use_skip_connections, use_batch_norm=use_batch_norm,
                       activation=activation)

        self.dense_soh = nn.Linear(32, 10)  # 修改为输出10个值
        self.dense_rul = nn.Linear(10, 1)  # 输入与输出维度对齐
        self.ac = nn.Sigmoid()

    def forward(self, x):
        # 调整输入维度以适应 TCN
        b, c, h, w = x.size()  # 获取输入维度 [batch_size, channels, height, width]
        x = x.view(b, h, c * w)  # 合并 channels 和 features 维度，形成新的通道数 [batch_size, sequence_length, channels*features]
        x = x.permute(0, 2, 1)  # 变换维度为 [batch_size, channels*features, sequence_length]
        x = self.tcn(x)  # 经过 TCN 网络处理

        soh = self.dense_soh(x.mean(dim=2))  # 将时间维度平均化，得到 [B, 10]（之前错误是因为平均化导致输出是 [B, 1]，改为 [B, 10]）
        rul = self.ac(self.dense_rul(soh))  # [B, 1]

        return rul, soh


if __name__ == '__main__':
    model_test = Model_TCN_only()
    fake_data = torch.randn([768, 4, 100, 10])  # 假数据，输入为 [batch_size, channels, sequence_length, features]
    soh, rul = model_test(fake_data)
    print(soh.shape, rul.shape)
