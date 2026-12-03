import torch
from torch import nn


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


class Model_single_branch(nn.Module):
    def __init__(self, input_height, input_channels, dense1_units, dense2_units):
        super(Model_single_branch, self).__init__()
        self.convBlock3 = convReLU(in_ch=input_channels, out_ch=64, kernel=3, stride=2, padding=0)
        self.pool3 = nn.MaxPool2d((2, 1), (2, 1))

        self.dense_1 = nn.Linear(64, dense1_units)
        self.ac_11 = nn.ReLU()

        self.dense_soh = nn.Linear(dense1_units, 1)
        self.dense_rul = nn.Linear(10, 1)  # 调整为 10，匹配 soh 的形状
        self.ac = nn.Sigmoid()

    def forward(self, x):
        x = self.convBlock3(x)
        x = self.pool3(x)  # [B, 64, ...]

        x = torch.mean(x, dim=2)  # [B, 64, 10]
        x = x.permute(0, 2, 1)  # [B, 10, 64]

        x = self.ac_11(self.dense_1(x))  # [B, 10, dense1_units]

        soh = self.dense_soh(x).squeeze(2)  # [B, 10]
        rul = self.ac(self.dense_rul(soh))  # [B, 1]

        return rul, soh


if __name__ == '__main__':
    model = Model_single_branch(100, 4, 64, 64)
    fake_data = torch.randn([256, 4, 100, 10])
    rul, soh = model(fake_data)
    print(soh.shape, rul.shape)
