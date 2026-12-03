import os
import time
import pickle
import csv
import math
import random
import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate
from datetime import datetime
import pandas as pd
from tool1 import EarlyStopping
from sklearn.metrics import roc_auc_score, mean_squared_error

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from thop import profile
import psutil
import GPUtil
import gc

from torch import nn
from torch.autograd import Variable
from torch.utils.data import DataLoader, Dataset, Sampler, TensorDataset
from torch.utils.data.sampler import RandomSampler

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

import warnings

warnings.filterwarnings('ignore')


# save dict
def save_obj(obj, name):
    with open(name + '.pkl', 'wb') as f:
        pickle.dump(obj, f)


# load dict
def load_obj(name: object) -> object:
    with open(name + '.pkl', 'rb') as f:
        return pickle.load(f)


def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def interp(v, q, num):
    f = interpolate.interp1d(v, q, kind='linear')
    v_new = np.linspace(v[0], v[-1], num)
    q_new = f(v_new)
    vq_new = np.concatenate((v_new.reshape(-1, 1), q_new.reshape(-1, 1)), axis=1)
    return q_new


# def get_xy(name, n_cyc, in_stride, fea_num, v_low, v_upp, q_low, q_upp, rul_factor, cap_factor):
#     """
#     Args:
#         n_cyc (int): The previous cycles number for model.1 input
#         in_stride (int): The interval in the previous cycles number
#         fea_num (int): The number of interpolation
#         v_low (float): Voltage minimum for normalization
#         v_upp (float): Voltage maximum for normalization
#         q_low (float): Capacity minimum for normalization
#         q_upp (float): Capacity maximum for normalization
#         rul_factor (float): The RUL factor for normalization
#         cap_factor (float): The capacity factor for normalization
#     """
#     A = load_obj(f'./data/our_data/{name}')[name]
#     A_rul = A['rul']
#     A_dq = A['dq']
#     A_df = A['data']
#
#     all_idx = list(A_dq.keys())[9:]
#     all_fea, rul_lbl, cap_lbl = [], [], []
#     for cyc in all_idx:
#         tmp = A_df[cyc]
#         tmp = tmp.loc[tmp['Status'].apply(lambda x: not 'discharge' in x)]
#
#         left = (tmp['Current (mA)'] < 5000).argmax() + 1
#         right = (tmp['Current (mA)'] < 1090).argmax() - 2
#
#         tmp = tmp.iloc[left:right]
#
#         tmp_v = tmp['Voltage (V)'].values
#         tmp_q = tmp['Capacity (mAh)'].values
#         tmp_t = tmp['Time (s)'].values
#         v_fea = interp(tmp_t, tmp_v, fea_num)
#         q_fea = interp(tmp_t, tmp_q, fea_num)
#
#         tmp_fea = np.hstack((v_fea.reshape(-1, 1), q_fea.reshape(-1, 1)))
#
#         all_fea.append(np.expand_dims(tmp_fea, axis=0))
#         rul_lbl.append(A_rul[cyc])
#         cap_lbl.append(A_dq[cyc])
#     all_fea = np.vstack(all_fea)
#     rul_lbl = np.array(rul_lbl)
#     cap_lbl = np.array(cap_lbl)
#
#     all_fea_c = all_fea.copy()
#     all_fea_c[:, :, 0] = (all_fea_c[:, :, 0] - v_low) / (v_upp - v_low)
#     all_fea_c[:, :, 1] = (all_fea_c[:, :, 1] - q_low) / (q_upp - q_low)
#     dif_fea = all_fea_c - all_fea_c[0:1, :, :]
#     all_fea = np.concatenate((all_fea, dif_fea), axis=2)
#
#     all_fea = np.lib.stride_tricks.sliding_window_view(all_fea, (n_cyc, fea_num, 4))
#     cap_lbl = np.lib.stride_tricks.sliding_window_view(cap_lbl, (n_cyc,))
#     all_fea = all_fea.squeeze(axis=(1, 2,))
#     rul_lbl = rul_lbl[n_cyc - 1:]
#     all_fea = all_fea[:, (in_stride - 1)::in_stride, :, :]
#     cap_lbl = cap_lbl[:, (in_stride - 1)::in_stride, ]
#
#     all_fea_new = np.zeros(all_fea.shape)
#     all_fea_new[:, :, :, 0] = (all_fea[:, :, :, 0] - v_low) / (v_upp - v_low)
#     all_fea_new[:, :, :, 1] = (all_fea[:, :, :, 1] - q_low) / (q_upp - q_low)
#     all_fea_new[:, :, :, 2] = all_fea[:, :, :, 2]
#     all_fea_new[:, :, :, 3] = all_fea[:, :, :, 3]
#     print(f'{name} length is {all_fea_new.shape[0]}',
#           'v_max:', '%.4f' % all_fea_new[:, :, :, 0].max(),
#           'q_max:', '%.4f' % all_fea_new[:, :, :, 1].max(),
#           'dv_max:', '%.4f' % all_fea_new[:, :, :, 2].max(),
#           'dq_max:', '%.4f' % all_fea_new[:, :, :, 3].max())
#     rul_lbl = rul_lbl / rul_factor
#     cap_lbl = cap_lbl / cap_factor
#
#     return all_fea_new, np.hstack((rul_lbl.reshape(-1, 1), cap_lbl))

# 获取 GPU 内存使用情况
def get_gpu_memory():
    gpus = GPUtil.getGPUs()
    gpu_memory_info = []
    for gpu in gpus:
        gpu_memory_info.append({
            "id": gpu.id,
            "memory_used": gpu.memoryUsed,
            "memory_total": gpu.memoryTotal,
            "gpu_utilization": gpu.load * 100,  # GPU 利用率
        })
    return gpu_memory_info

# 获取 CPU 内存使用情况
def get_cpu_memory():
    process = psutil.Process()
    memory_info = process.memory_info()
    return memory_info.rss / (1024 ** 2)  # 以 MB 为单位的物理内存使用量


def get_model_params(model):
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total_params, trainable_params


def get_model_size_mb(model):
    param_size = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    buffer_size = sum(buffer.numel() * buffer.element_size() for buffer in model.buffers())
    return (param_size + buffer_size) / (1024 ** 2)


def save_metrics_to_csv(metrics_dict, filename='model_metrics.csv', append=True):
    metrics_dict['record_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    df = pd.DataFrame([metrics_dict])
    if append and os.path.exists(filename):
        df.to_csv(filename, mode='a', header=False, index=False)
    else:
        df.to_csv(filename, mode='w', header=True, index=False)
    print(f"性能指标已保存到 {filename}")
    return filename

# 定义辅助函数，用于将内存数据写入CSV文件
# 定义保存内存使用数据的函数
def save_memory_usage_to_csv(memory_usage_data, filename='epoch_memory_usage-CT.csv'):
    with open(filename, mode='a', newline='') as file:  # 使用 'a' 模式追加写入
        writer = csv.writer(file)

        # 如果是第一次写入文件，写入表头
        if file.tell() == 0:
            writer.writerow(
                ['Epoch', 'CPU Memory Usage (MB)', 'GPU ID', 'GPU Memory Used (MB)', 'GPU Memory Total (MB)',
                 'GPU Utilization (%)'])

        # 写入当前批次的数据
        writer.writerows(memory_usage_data)
    print(f"数据已保存到 {filename}")

class Trainer():

    def __init__(self, lr, n_epochs, device, patience, lamda, alpha, model_name):
        """
        Args:
            lr (float): Learning rate
            n_epochs (int): The number of training epoch
            device: 'cuda' or 'cpu'
            patience (int): How long to wait after last time validation loss improved.
            lamda (float): The weight of RUL loss
            alpha (List: [float]): The weights of Capacity loss
            model_name (str): The model.1 save path
        """
        self.lr = lr
        self.n_epochs = n_epochs
        self.device = device
        self.patience = patience
        self.model_name = model_name
        self.lamda = lamda
        self.alpha = alpha

    def train(self, train_loader, valid_loader, model, load_model, weight_decay=0, clip_grad=1.0, save_metrics=False):
        model = model.to(self.device)
        device = self.device
        optimizer = optim.Adam(model.parameters(), lr=self.lr, weight_decay=weight_decay)
        model_name = self.model_name
        lamda = self.lamda
        alpha = self.alpha

        loss_fn = nn.MSELoss()
        early_stopping = EarlyStopping(self.patience, verbose=True)
        loss_fn.to(self.device)

        # 初始化GradScaler
        scaler = GradScaler()

        # Training
        train_loss = []
        valid_loss = []
        total_loss = []

        # 初始化一个列表，用于存储所有Epoch的数据
        memory_usage_data = []
        # 设置每n个Epoch保存一次数据的频率
        save_frequency = 50

        epoch_times = []
        total_train_start_time = time.time()
        total_params, trainable_params = get_model_params(model)
        model_size_mb = get_model_size_mb(model)

        for epoch in range(self.n_epochs):
            epoch_start_time = time.time()
            model.train()
            y_true, y_pred = [], []
            losses = []
            for step, (x, y) in enumerate(train_loader):
                optimizer.zero_grad()
                x = x.to(device)
                y = y.to(device)

                # 在autocast上下文中进行前向和后向传播
                with autocast():
                    y_, soh_ = model(x, x)
                    loss = lamda * loss_fn(y_.squeeze(), y[:, 0])
                    for i in range(y.shape[1] - 1):
                        loss += loss_fn(soh_[:, i], y[:, i + 1]) * alpha[i]

                # 使用GradScaler缩放损失进行反向传播
                scaler.scale(loss).backward()

                # 梯度裁剪
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

                # 使用GradScaler执行优化步骤
                scaler.step(optimizer)

                # 更新缩放器
                scaler.update()

                losses.append(loss.cpu().detach().numpy())
                y_pred.append(y_)
                y_true.append(y[:, 0])

            y_true = torch.cat(y_true, axis=0)
            y_pred = torch.cat(y_pred, axis=0)
            epoch_loss = mean_squared_error(y_true.cpu().detach().numpy(), y_pred.cpu().detach().numpy())
            train_loss.append(epoch_loss)
            losses = np.mean(losses)
            total_loss.append(losses)
            epoch_times.append(time.time() - epoch_start_time)
            # 在每个 epoch 结束后进行垃圾回收
            # gc.collect()
            #
            # # 如果使用了 GPU，可以同步 GPU 内存清理
            # if torch.cuda.is_available():
            #     torch.cuda.empty_cache()
            #     torch.cuda.ipc_collect()

            # 监控 GPU 和 CPU 内存使用情况
            gpu_memory_info = get_gpu_memory()
            cpu_memory_usage = get_cpu_memory()

            print(f"Epoch {epoch} - CPU Memory Usage: {cpu_memory_usage:.2f} MB")
            for gpu_info in gpu_memory_info:
                print(
                    f"  GPU {gpu_info['id']} - Memory Used: {gpu_info['memory_used']:.2f} MB / {gpu_info['memory_total']:.2f} MB, GPU Utilization: {gpu_info['gpu_utilization']:.2f}%")

                # 将数据保存到列表中
                memory_usage_data.append([
                    epoch,
                    f"{cpu_memory_usage:.2f}",
                    gpu_info['id'],
                    f"{gpu_info['memory_used']:.2f}",
                    f"{gpu_info['memory_total']:.2f}",
                    f"{gpu_info['gpu_utilization']:.2f}"
                ])

            # validate
            model.eval()
            y_true, y_pred = [], []
            with torch.no_grad():
                for step, (x, y) in enumerate(valid_loader):
                    x = x.to(device)
                    y = y.to(device)

                    with autocast():
                        y_, soh_ = model(x, x)

                    y_pred.append(y_)
                    y_true.append(y[:, 0])

            y_true = torch.cat(y_true, axis=0)
            y_pred = torch.cat(y_pred, axis=0)
            epoch_loss = mean_squared_error(y_true.cpu().detach().numpy(), y_pred.cpu().detach().numpy())
            valid_loss.append(epoch_loss)

            if self.n_epochs > 100:
                if (epoch % 100 == 0):
                    print('Epoch number : ', epoch)
                    print(f'-- "train" loss {train_loss[-1]:.4}', f'-- "valid" loss {epoch_loss:.4}',
                          f'-- "total" loss {losses:.4}')
            else:
                print(f'-- "train" loss {train_loss[-1]:.4}', f'-- "valid" loss {epoch_loss:.4}',
                      f'-- "total" loss {losses:.4}')

            early_stopping(epoch_loss, model, f'{model_name}_best.pt')
            if early_stopping.early_stop:
                break
        # 调用辅助函数保存CSV文件
        # save_memory_usage_to_csv(memory_usage_data)
            # 每 save_frequency 个 epoch 保存一次数据，并清空缓存
            if (epoch + 1) % save_frequency == 0:
                save_memory_usage_to_csv(memory_usage_data)  # 保存到CSV
                # memory_usage_data.clear()  # 清空缓存

        # 确保最后的未保存数据也被写入CSV
        if memory_usage_data:
            save_memory_usage_to_csv(memory_usage_data)

        if load_model:
            model.load_state_dict(torch.load(f'{model_name}_best.pt'))
        else:
            torch.save(model.state_dict(), f'{model_name}_end.pt')

        if save_metrics:
            total_train_time = time.time() - total_train_start_time
            avg_epoch_time = np.mean(epoch_times) if epoch_times else 0
            train_metrics = {
                'model_name': model_name,
                'total_params': total_params,
                'trainable_params': trainable_params,
                'model_size_mb': model_size_mb,
                'total_train_time_s': total_train_time,
                'avg_epoch_time_s': avg_epoch_time,
                'final_train_loss': train_loss[-1] if train_loss else None,
                'final_valid_loss': valid_loss[-1] if valid_loss else None,
                'final_added_loss': None,
                'final_physics_loss': None,
                'physics_k': None,
                'physics_z': None,
                'lambda_physics': None,
            }
            save_metrics_to_csv(train_metrics, f'{model_name}_train_metrics.csv')

        return model, train_loss, valid_loss, total_loss

    def test(self, test_loader, model, enable_profiling=True, save_csv=True, csv_filename=None):
        model = model.to(self.device)
        device = self.device

        y_true, y_pred, soh_true, soh_pred = [], [], [], []

        if enable_profiling:
            batch_times = []
            total_samples = 0
            peak_memory_mb = 0

            sample_x, _, = next(iter(test_loader))
            sample_x = sample_x.to(device)
            sample_batch_size = sample_x.size(0)
            flops_total, _ = profile(model, inputs=(sample_x, sample_x), verbose=False)
            flops_per_sample = flops_total / sample_batch_size
        model.eval()
        with torch.no_grad():
            for step, (x, y) in enumerate(test_loader):
                x = x.to(device)
                y = y.to(device)

                if enable_profiling:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    batch_start_time = time.time()

                with autocast():
                    y_, soh_ = model(x, x)

                if enable_profiling:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        peak_memory_mb = max(peak_memory_mb, torch.cuda.max_memory_allocated() / (1024 ** 2))
                    batch_times.append(time.time() - batch_start_time)
                    total_samples += x.size(0)

                y_pred.append(y_)
                y_true.append(y[:, 0])
                soh_pred.append(soh_)
                soh_true.append(y[:, 1:])

            y_true = torch.cat(y_true, axis=0)
            y_pred = torch.cat(y_pred, axis=0)
            soh_true = torch.cat(soh_true, axis=0)
            soh_pred = torch.cat(soh_pred, axis=0)
            mse_loss = mean_squared_error(y_true.cpu().detach().numpy(), y_pred.cpu().detach().numpy())

        if enable_profiling:
            total_inference_time = sum(batch_times)
            avg_batch_time = np.mean(batch_times) * 1000 if batch_times else 0
            throughput = total_samples / total_inference_time if total_inference_time > 0 else 0
            total_flops = flops_per_sample * total_samples

            if save_csv:
                if csv_filename is None:
                    csv_filename = f'{self.model_name}_inference_metrics.csv'
                inference_metrics = {
                    'model_name': self.model_name,
                    'peak_memory_mb': peak_memory_mb,
                    'throughput_samples_per_s': throughput,
                    'avg_batch_time_ms': avg_batch_time,
                    'total_flops': total_flops,
                    'flops_per_sample': flops_per_sample,
                    'total_samples': total_samples,
                    'total_inference_time_s': total_inference_time,
                }
                save_metrics_to_csv(inference_metrics, csv_filename)
        return y_true, y_pred, mse_loss, soh_true, soh_pred


class FineTrainer():

    def __init__(self, lr, n_epochs, device, patience, lamda, train_alpha, valid_alpha, model_name):
        """
        Args:
            lr (float): Learning rate
            n_epochs (int): The number of training epoch
            device: 'cuda' or 'cpu'
            patience (int): How long to wait after last time validation loss improved.
            lamda (float): The weight of RUL loss. In fine-tuning part, set 0.
            train_alpha (List: [float]): The weights of Capacity loss in model.1 training
            valid_alpha (List: [float]): The weights of Capacity loss in model.1 validation
            model_name (str): The model.1 save path
        """
        self.lr = lr
        self.n_epochs = n_epochs
        self.device = device
        self.patience = patience
        self.model_name = model_name
        self.lamda = lamda
        self.train_alpha = train_alpha
        self.valid_alpha = valid_alpha
        self.total_test_time = 0  # 初始化总测试阶段推理时间
        self.total_test_flops = 0  # 初始化总测试阶段FLOPS

    def train(self, train_loader, valid_loader, model, load_model=True, clip_grad=1.0, save_metrics=True):
        model = model.to(self.device)
        device = self.device
        optimizer = optim.Adam(model.parameters(), lr=self.lr)
        model_name = self.model_name
        lamda = self.lamda
        train_alpha = self.train_alpha
        valid_alpha = self.valid_alpha

        loss_fn = nn.MSELoss()
        early_stopping = EarlyStopping(self.patience, verbose=True)
        loss_fn.to(self.device)

        # 初始化GradScaler
        scaler = GradScaler()

        # Training
        train_loss = []
        valid_loss = []
        total_loss = []
        added_loss = []

        epoch_times = []
        total_train_start_time = time.time()
        total_params, trainable_params = get_model_params(model)
        model_size_mb = get_model_size_mb(model)

        for epoch in range(self.n_epochs):
            epoch_start_time = time.time()
            model.train()
            y_true, y_pred = [], []
            losses = []
            for step, (x, y) in enumerate(train_loader):
                optimizer.zero_grad()
                x = x.to(device)
                y = y.to(device)

                # 在autocast上下文中进行前向和后向传播
                with autocast():
                    y_, soh_ = model(x, x)
                    soh_ = soh_.view(y_.shape[0], -1)
                    loss = lamda * loss_fn(y_.squeeze(), y[:, 0])
                    for i in range(y.shape[1] - 1):
                        loss += loss_fn(soh_[:, i], y[:, i + 1]) * train_alpha[i]

                # 使用GradScaler缩放损失进行反向传播
                scaler.scale(loss).backward()

                # 梯度裁剪
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

                # 使用GradScaler执行优化步骤
                scaler.step(optimizer)

                # 更新缩放器
                scaler.update()

                losses.append(loss.cpu().detach().numpy())
                y_pred.append(y_)
                y_true.append(y[:, 0])

            y_true = torch.cat(y_true, axis=0)
            y_pred = torch.cat(y_pred, axis=0)
            epoch_loss = mean_squared_error(y_true.cpu().detach().numpy(), y_pred.cpu().detach().numpy())
            train_loss.append(epoch_loss)
            losses = np.mean(losses)
            total_loss.append(losses)
            epoch_times.append(time.time() - epoch_start_time)

            # validate
            model.eval()
            y_true, y_pred, all_true, all_pred = [], [], [], []
            with torch.no_grad():
                for step, (x, y) in enumerate(valid_loader):
                    x = x.to(device)
                    y = y.to(device)

                    with autocast():
                        y_, soh_ = model(x, x)
                        soh_ = soh_.view(y_.shape[0], -1)

                    y_pred.append(y_)
                    y_true.append(y[:, 0])
                    all_true.append(y[:, 1:])
                    all_pred.append(soh_)

            y_true = torch.cat(y_true, axis=0)
            y_pred = torch.cat(y_pred, axis=0)
            all_true = torch.cat(all_true, axis=0)
            all_pred = torch.cat(all_pred, axis=0)
            epoch_loss = mean_squared_error(y_true.cpu().detach().numpy(), y_pred.cpu().detach().numpy())
            valid_loss.append(epoch_loss)

            temp = 0
            for i in range(all_true.shape[1]):
                temp += mean_squared_error(all_true[0:1, i].cpu().detach().numpy(),
                                           all_pred[0:1, i].cpu().detach().numpy()) * valid_alpha[i]
            added_loss.append(temp)

            if self.n_epochs >= 50:
                if (epoch % 50 == 0 and epoch != 0):
                    print('Epoch number : ', epoch)
                    print(f'-- "train" loss {train_loss[-1]:.4}', f'-- "valid" loss {epoch_loss:.4}',
                          f'-- "total" loss {losses:.4}', f'-- "added" loss {temp:.4}')
            else:
                print(f'-- "train" loss {train_loss[-1]:.4}', f'-- "valid" loss {epoch_loss:.4}',
                      f'-- "total" loss {losses:.4}', f'-- "added" loss {temp:.4}')

            early_stopping(temp, model, f'{model_name}_fine_best.pt')
            if early_stopping.early_stop:
                break

        if load_model:
            model.load_state_dict(torch.load(f'{model_name}_fine_best.pt'))
        else:
            torch.save(model.state_dict(), f'{model_name}_fine_end.pt')

        if save_metrics:
            total_train_time = time.time() - total_train_start_time
            avg_epoch_time = np.mean(epoch_times) if epoch_times else 0
            finetune_metrics = {
                'model_name': model_name,
                'total_params': total_params,
                'trainable_params': trainable_params,
                'model_size_mb': model_size_mb,
                'total_train_time_s': total_train_time,
                'avg_epoch_time_s': avg_epoch_time,
                'final_train_loss': train_loss[-1] if train_loss else None,
                'final_valid_loss': valid_loss[-1] if valid_loss else None,
                'final_added_loss': added_loss[-1] if added_loss else None,
                'final_physics_loss': None,
                'physics_k': None,
                'physics_z': None,
                'lambda_physics': None,
            }
            save_metrics_to_csv(finetune_metrics, f'{model_name}_finetune_metrics.csv')

        return model, train_loss, valid_loss, total_loss, added_loss

    def test(self, test_loader, model, enable_profiling=True, save_csv=True, csv_filename=None):
        model = model.to(self.device)
        device = self.device

        y_true, y_pred, soh_true, soh_pred = [], [], [], []

        if enable_profiling:
            batch_times = []
            total_samples = 0
            peak_memory_mb = 0

            sample_x, _ = next(iter(test_loader))
            sample_x = sample_x.to(device)
            sample_batch_size = sample_x.size(0)
            flops_total, _ = profile(model, inputs=(sample_x, sample_x), verbose=False)
            flops_per_sample = flops_total / sample_batch_size

        model.eval()
        with torch.no_grad():
            for step, (x, y) in enumerate(test_loader):
                x = x.to(device)
                y = y.to(device)

                if enable_profiling:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    batch_start_time = time.time()

                with autocast():
                    y_, soh_ = model(x, x)

                    soh_ = soh_.view(y_.shape[0], -1)

                if enable_profiling:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        peak_memory_mb = max(peak_memory_mb, torch.cuda.max_memory_allocated() / (1024 ** 2))
                    batch_times.append(time.time() - batch_start_time)
                    total_samples += x.size(0)

                y_pred.append(y_)
                y_true.append(y[:, 0])
                soh_pred.append(soh_)
                soh_true.append(y[:, 1:])

            y_true = torch.cat(y_true, axis=0)
            y_pred = torch.cat(y_pred, axis=0)
            soh_true = torch.cat(soh_true, axis=0)
            soh_pred = torch.cat(soh_pred, axis=0)
            mse_loss = mean_squared_error(y_true.cpu().detach().numpy(), y_pred.cpu().detach().numpy())

        if enable_profiling:
            total_inference_time = sum(batch_times)
            avg_batch_time = np.mean(batch_times) * 1000 if batch_times else 0
            throughput = total_samples / total_inference_time if total_inference_time > 0 else 0
            total_flops = flops_per_sample * total_samples

            if save_csv:
                if csv_filename is None:
                    csv_filename = f'{self.model_name}_inference_metrics.csv'
                inference_metrics = {
                    'model_name': self.model_name,
                    'peak_memory_mb': peak_memory_mb,
                    'throughput_samples_per_s': throughput,
                    'avg_batch_time_ms': avg_batch_time,
                    'total_flops': total_flops,
                    'flops_per_sample': flops_per_sample,
                    'total_samples': total_samples,
                    'total_inference_time_s': total_inference_time,
                }
                save_metrics_to_csv(inference_metrics, csv_filename)
        return y_true, y_pred, mse_loss, soh_true, soh_pred
