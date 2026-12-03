import torch
import torch.nn.functional as F
import torch.optim as optim
from torch import nn
from torch.autograd import Variable
from torch.utils.data import DataLoader, Dataset, Sampler, TensorDataset
from torch.utils.data.sampler import RandomSampler

class BidirectionalLSTM(nn.Module):
    """
    函数的主要作用：
    定义了神经网络模块BidirectionalLSTM，包含了LSTM层和线性层(全连接层)两层，还有一个丢弃层，
    但是丢弃层是选择性使用的，它可以接受输入数据，通过LSTM层进行处理，然后通过线性层输出结果
    """
    def __init__(self, nIn, nHidden, nOut, dropout):
        super(BidirectionalLSTM, self).__init__()
        """
        Args:
            nIn (int): The number of input units
            nHidden (int): The number of hidden units
            nOut (int): The number of output units
        """
        # 建立一个长短时记忆网络（lstm）层，它将输入维度 nIn 映射到隐藏状态维度 nHidden
        self.rnn = nn.LSTM(nIn, nHidden, bidirectional=False, batch_first=True)#bidirectional=False确定lstm是双向还是单向  这个是单向的

        # 创建一个线性层，将LSTM的输出维度 nHidden 映射到输出维度 nOut
        self.embedding = nn.Linear(nHidden, nOut)

        # 配置是否使用丢弃（dropout）层
        if dropout:
            self.dropout = nn.Dropout(p=0.2)
        else:
            self.dropout = None

    def forward(self, input):
        # print("Input shape before LSTM:", input.shape)  # 调试信息
        recurrent, _ = self.rnn(input)  # 输入数据传递给LSTM层
        b, T, h = recurrent.size()      # 获取recurrent中维度信息

        # 检查是否启用了丢弃层（dropout）
        if self.dropout:
            recurrent = self.dropout(recurrent)

        output = self.embedding(recurrent.reshape(b * T, h))  # 使用 reshape 代替 view
        output = output.contiguous().view(b, T, -1)  # 重新塑造output张量

        return output  # 返回前向传播的结果

class LSTMOnly(nn.Module):
    def __init__(self, ni,  nh, no, n_rnn=2, dropout=False, sigmoid=False):
        """
        Args:
            ni (int): The number of input units
            no (int): The number of output units
            nh (int): The number of hidden units
        """
        super(LSTMOnly, self).__init__()
        self.sigmoid = sigmoid

        # 创建一个RNN（循环神经网络）模块，该模块包含了两个BidirectionalLSTM层
        self.rnn = nn.Sequential(
            BidirectionalLSTM(ni, nh, nh, dropout),#400,128,128,
            BidirectionalLSTM(nh, nh, no, dropout)#128,128,64
        )

        self.rul = nn.Linear(10, 1)
        self.soh = nn.Linear(256, 1)

    def forward(self, input):
        """
            Input shape: [b, T, ni]
            Output shape:
                rul [b, 1]
                soh [b, 10]
        """
        output = self.rnn(input)  # 处理输入数据

        soh = self.soh(output).squeeze()  # 输出状态健康度的估计值
        if not self.sigmoid:
            rul = self.rul(soh)  # 输出剩余使用寿命的估计值（未使用sigmoid函数）
        else:
            rul = F.sigmoid(self.rul(soh))  # 输出剩余使用寿命的估计值（使用sigmoid函数）

        return rul, soh  # 返回寿命的估计值和状态健康度的估计值
