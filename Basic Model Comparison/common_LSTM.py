import os
import time
import pickle
import csv
import psutil
import GPUtil
import math
import random
import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate
from datetime import datetime
import pandas as pd
from tool1 import EarlyStopping
from sklearn.metrics import roc_auc_score, mean_squared_error
import time
import torch
import torch.nn.functional as F
import torch.optim as optim

from torch import nn
from torch.autograd import Variable
from torch.utils.data import DataLoader, Dataset, Sampler, TensorDataset
from torch.utils.data.sampler import RandomSampler
from thop import profile

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

import warnings

warnings.filterwarnings('ignore')


# save dict
def save_obj(obj, name):
    with open(name + '.pkl', 'wb') as f:
        pickle.dump(obj, f)


# load dict
def load_obj(name):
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

###定义学习率衰减
def adjust_learning_rate(optimizer, epoch, decay_step=10, decay_rate=0.9):
    if epoch % decay_step == 0:
        for param_group in optimizer.param_groups:
            param_group['lr'] = param_group['lr'] * decay_rate
#######
####学习率预热 增加
def warmup_learning_rate1(optimizer, epoch, warmup_epochs=1000, base_lr=8e-4, max_lr=8e-4):
    if epoch < warmup_epochs:
        lr = base_lr + (max_lr - base_lr) * epoch / warmup_epochs
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
#
def warmup_learning_rate2(optimizer, epoch, warmup_epochs=20, base_lr=8e-4, max_lr=8e-4):
    if epoch < warmup_epochs:
        lr = base_lr + (max_lr - base_lr) * epoch / warmup_epochs
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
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
def save_memory_usage_to_csv(memory_usage_data, filename='epoch_memory_usage-LSTM.1.csv'):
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
###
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
            model_name (str): The model save path
        """
        self.lr = lr
        self.n_epochs = n_epochs
        self.device = device
        self.patience = patience
        self.model_name = model_name
        self.lamda = lamda
        self.alpha = alpha

    def train(self, train_loader, valid_loader, model, load_model, save_metrics=True):
        model = model.to(self.device)
        device = self.device
        optimizer = optim.Adam(model.parameters(), lr=self.lr, )
        model_name = self.model_name
        lamda = self.lamda
        alpha = self.alpha

        loss_fn = nn.MSELoss()
        early_stopping = EarlyStopping(self.patience, verbose=True)
        loss_fn.to(self.device)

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
                x = x.permute(0, 3, 1, 2)  # torch.Size([256, 10, 4, 100])
                x = x.view(x.size(0), x.size(1), -1)
                y_, soh_ = model(x)

                loss = lamda * loss_fn(y_.squeeze(), y[:, 0])

                for i in range(y.shape[1] - 1):
                    loss += loss_fn(soh_[:, i], y[:, i + 1]) * alpha[i]

                loss.backward()
                optimizer.step()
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
            # 如果使用了 GPU，可以同步 GPU 内存清理
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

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
                    x = x.permute(0, 3, 1, 2)  # torch.Size([256, 10, 4, 100])
                    x = x.view(x.size(0), x.size(1), -1)
                    y_, soh_ = model(x)

                    y_pred.append(y_)
                    y_true.append(y[:, 0])

            y_true = torch.cat(y_true, axis=0)
            y_pred = torch.cat(y_pred, axis=0)
            epoch_loss = mean_squared_error(y_true.cpu().detach().numpy(), y_pred.cpu().detach().numpy())
            valid_loss.append(epoch_loss)

            if self.n_epochs > 100:
                if (epoch % 100 == 0 and epoch != 0):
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

            sample_x, _ = next(iter(test_loader))
            sample_x = sample_x.to(device)
            sample_x = sample_x.permute(0, 3, 1, 2)
            sample_x = sample_x.view(sample_x.size(0), sample_x.size(1), -1)
            sample_batch_size = sample_x.size(0)
            flops_total, _ = profile(model, inputs=(sample_x,), verbose=False)
            flops_per_sample = flops_total / sample_batch_size

        model.eval()
        with torch.no_grad():
            for step, (x, y) in enumerate(test_loader):
                x = x.to(device)
                y = y.to(device)
                x = x.permute(0, 3, 1, 2)  # torch.Size([256, 10, 4, 100])
                x = x.view(x.size(0), x.size(1), -1)

                if enable_profiling:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    batch_start_time = time.time()

                y_, soh_ = model(x)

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
            train_alpha (List: [float]): The weights of Capacity loss in model training
            valid_alpha (List: [float]): The weights of Capacity loss in model validation
            model_name (str): The model save path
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

    def train(self, train_loader, valid_loader, model, load_model, save_metrics=True):
        model = model.to(self.device)
        device = self.device
        optimizer = optim.Adam(model.parameters(), lr=self.lr, )
        model_name = self.model_name
        lamda = self.lamda
        train_alpha = self.train_alpha
        valid_alpha = self.valid_alpha

        loss_fn = nn.MSELoss()
        early_stopping = EarlyStopping(self.patience, verbose=True)
        loss_fn.to(self.device)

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
                x = x.permute(0, 3, 1, 2)  # torch.Size([256, 10, 4, 100])
                x = x.view(x.size(0), x.size(1), -1)
                y_, soh_ = model(x)
                soh_ = soh_.view(y_.shape[0], -1)

                loss = lamda * loss_fn(y_.squeeze(), y[:, 0])

                for i in range(y.shape[1] - 1):
                    loss += loss_fn(soh_[:, i], y[:, i + 1]) * train_alpha[i]

                loss.backward()
                optimizer.step()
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
                    x = x.permute(0, 3, 1, 2)  # torch.Size([256, 10, 4, 100])
                    x = x.view(x.size(0), x.size(1), -1)
                    y_, soh_ = model(x)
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

            if self.n_epochs > 10:
                if (epoch % 200 == 0 and epoch != 0):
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
            sample_x = sample_x.permute(0, 3, 1, 2)
            sample_x = sample_x.view(sample_x.size(0), sample_x.size(1), -1)
            sample_batch_size = sample_x.size(0)
            flops_total, _ = profile(model, inputs=(sample_x,), verbose=False)
            flops_per_sample = flops_total / sample_batch_size

        model.eval()
        with torch.no_grad():
            for step, (x, y) in enumerate(test_loader):
                x = x.to(device)
                y = y.to(device)
                x = x.permute(0, 3, 1, 2)  # torch.Size([256, 10, 4, 100])
                x = x.view(x.size(0), x.size(1), -1)

                if enable_profiling:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    batch_start_time = time.time()

                y_, soh_ = model(x)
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


# ============= PINN Trainer with Physics Constraints =============
class PINNTrainer:
    """
    Physics-Informed Neural Network Trainer
    Integrates physical constraints into the training loss
    """
    def __init__(self, lr, n_epochs, device, patience, lamda, alpha, model_name, 
                 lambda_physics=0.1, lambda_mono=1.0, lambda_decay=1.0):
        """
        Args:
            lr (float): Learning rate
            n_epochs (int): Number of training epochs
            device: 'cuda' or 'cpu'
            patience (int): Early stopping patience
            lamda (float): Weight of RUL loss
            alpha (List[float]): Weights of SOH loss
            model_name (str): Model save path
            lambda_physics (float): Weight of physics loss (default: 0.1)
            lambda_mono (float): Weight of monotonic constraint (default: 1.0)
            lambda_decay (float): Weight of decay model constraint (default: 1.0)
        """
        self.lr = lr
        self.n_epochs = n_epochs
        self.device = device
        self.patience = patience
        self.model_name = model_name
        self.lamda = lamda
        self.alpha = alpha
        self.lambda_physics = lambda_physics
        self.lambda_mono = lambda_mono
        self.lambda_decay = lambda_decay

    def train(self, train_loader, valid_loader, model, load_model, save_metrics=True):
        """
        Train PINN model with physics constraints
        
        Args:
            train_loader: Training data loader
            valid_loader: Validation data loader
            model: PINN model
            load_model: Whether to load existing model
            save_metrics: Whether to save training metrics to CSV
        """
        from model_PINN import compute_physics_loss
        
        model = model.to(self.device)
        device = self.device
        optimizer = optim.Adam(model.parameters(), lr=self.lr)
        model_name = self.model_name
        lamda = self.lamda
        alpha = self.alpha

        loss_fn = nn.MSELoss()
        early_stopping = EarlyStopping(self.patience, verbose=True)
        loss_fn.to(self.device)

        train_loss = []
        valid_loss = []
        total_loss = []
        physics_loss_history = []
        memory_usage_data = []
        save_frequency = 50
        
        # 训练时间统计
        epoch_times = []
        total_train_start = time.time()
        
        # 模型统计信息
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
        
        print(f"\n{'='*60}")
        print(f"PINN Model Training Started")
        print(f"Total Parameters: {total_params:,}")
        print(f"Trainable Parameters: {trainable_params:,}")
        print(f"Model Size: {model_size_mb:.2f} MB")
        print(f"Physics Loss Weight: {self.lambda_physics}")
        print(f"{'='*60}\n")

        for epoch in range(self.n_epochs):
            epoch_start = time.time()
            model.train()
            y_true, y_pred = [], []
            losses = []
            physics_losses = []
            
            for step, (x, y, timesteps) in enumerate(train_loader):
                optimizer.zero_grad()

                x = x.to(device)
                y = y.to(device)
                timesteps = timesteps.to(device)
                
                x = x.permute(0, 3, 1, 2)
                x = x.reshape(x.size(0), x.size(1), -1)
                
                # Forward pass with physics
                y_, soh_, soh_physics = model(x, timesteps)

                # Data-driven loss
                rul_loss = lamda * loss_fn(y_.squeeze(), y[:, 0])
                soh_loss = sum(loss_fn(soh_[:, i], y[:, i + 1]) * alpha[i] 
                              for i in range(y.shape[1] - 1))
                data_loss = rul_loss + soh_loss
                
                # Physics-informed loss
                physics_loss, loss_dict = compute_physics_loss(
                    soh_, timesteps, model, 
                    self.lambda_mono, self.lambda_decay
                )
                
                # Total loss
                loss = data_loss + self.lambda_physics * physics_loss

                loss.backward()
                optimizer.step()
                
                losses.append(loss.cpu().detach().numpy())
                physics_losses.append(physics_loss.cpu().detach().numpy())
                y_pred.append(y_)
                y_true.append(y[:, 0])

            epoch_time = time.time() - epoch_start
            epoch_times.append(epoch_time)
            
            y_true = torch.cat(y_true, axis=0)
            y_pred = torch.cat(y_pred, axis=0)
            epoch_loss = mean_squared_error(y_true.cpu().detach().numpy(), 
                                           y_pred.cpu().detach().numpy())
            train_loss.append(epoch_loss)
            losses_mean = np.mean(losses)
            total_loss.append(losses_mean)
            physics_loss_mean = np.mean(physics_losses)
            physics_loss_history.append(physics_loss_mean)
            
            # GPU/CPU监控
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gpu_memory_info = get_gpu_memory()
            cpu_memory_usage = get_cpu_memory()
            
            for gpu_info in gpu_memory_info:
                memory_usage_data.append([
                    epoch, f"{cpu_memory_usage:.2f}", gpu_info['id'],
                    f"{gpu_info['memory_used']:.2f}",
                    f"{gpu_info['memory_total']:.2f}",
                    f"{gpu_info['gpu_utilization']:.2f}"
                ])

            # Validation
            model.eval()
            y_true, y_pred = [], []
            with torch.no_grad():
                for step, (x, y, timesteps) in enumerate(valid_loader):
                    x = x.to(device)
                    y = y.to(device)
                    timesteps = timesteps.to(device)
                    x = x.permute(0, 3, 1, 2)
                    x = x.reshape(x.size(0), x.size(1), -1)
                    y_, soh_ = model(x)
                    y_pred.append(y_)
                    y_true.append(y[:, 0])

            y_true = torch.cat(y_true, axis=0)
            y_pred = torch.cat(y_pred, axis=0)
            valid_epoch_loss = mean_squared_error(y_true.cpu().detach().numpy(), 
                                                 y_pred.cpu().detach().numpy())
            valid_loss.append(valid_epoch_loss)

            if self.n_epochs > 100:
                if (epoch % 100 == 0 and epoch != 0):
                    params = model.get_physics_params()
                    print(f'Epoch {epoch} - Train: {train_loss[-1]:.4f}, '
                          f'Valid: {valid_epoch_loss:.4f}, Total: {losses_mean:.4f}, '
                          f'Physics: {physics_loss_mean:.4f} | '
                          f'k={params["k"]:.4f}, z={params["z"]:.4f}')
            else:
                params = model.get_physics_params()
                print(f'Epoch {epoch} - Train: {train_loss[-1]:.4f}, '
                      f'Valid: {valid_epoch_loss:.4f}, Physics: {physics_loss_mean:.4f}')

            early_stopping(valid_epoch_loss, model, f'{model_name}_best.pt')
            if early_stopping.early_stop:
                print("Early stopping triggered")
                break
                
            if (epoch + 1) % save_frequency == 0:
                save_memory_usage_to_csv(memory_usage_data, 
                                        f'epoch_memory_usage-PINN.csv')

        if memory_usage_data:
            save_memory_usage_to_csv(memory_usage_data, 
                                    f'epoch_memory_usage-PINN.csv')
        
        total_train_time = time.time() - total_train_start
        avg_epoch_time = np.mean(epoch_times)
        
        print(f"\n{'='*60}")
        print(f"Training Completed")
        print(f"Total Training Time: {total_train_time:.2f}s")
        print(f"Average Epoch Time: {avg_epoch_time:.2f}s")
        
        final_params = model.get_physics_params()
        print(f"\nLearned Physics Parameters:")
        print(f"  Decay rate (k): {final_params['k']:.6f}")
        print(f"  Decay exponent (z): {final_params['z']:.6f}")
        print(f"{'='*60}\n")
        
        # 保存训练指标
        if save_metrics:
            metrics = {
                'model_name': model_name,
                'total_params': total_params,
                'trainable_params': trainable_params,
                'model_size_mb': model_size_mb,
                'total_train_time_s': total_train_time,
                'avg_epoch_time_s': avg_epoch_time,
                'final_train_loss': train_loss[-1],
                'final_valid_loss': valid_loss[-1],
                'final_physics_loss': physics_loss_history[-1],
                'physics_k': final_params['k'],
                'physics_z': final_params['z'],
                'lambda_physics': self.lambda_physics
            }
            
            df = pd.DataFrame([metrics])
            csv_file = f'{model_name}_train_metrics.csv'
            df.to_csv(csv_file, index=False)
            print(f"Training metrics saved to {csv_file}")

        if load_model:
            model.load_state_dict(torch.load(f'{model_name}_best.pt'))
        else:
            torch.save(model.state_dict(), f'{model_name}_end.pt')

        return model, train_loss, valid_loss, total_loss

    def test(self, test_loader, model, enable_profiling=True, save_csv=True):
        """
        Test PINN model with performance profiling
        
        Args:
            test_loader: Test data loader
            model: Trained PINN model
            enable_profiling: Whether to enable performance profiling
            save_csv: Whether to save inference metrics to CSV
        """
        model = model.to(self.device)
        model.eval()
        device = self.device

        y_true, y_pred, soh_true, soh_pred = [], [], [], []
        
        if enable_profiling:
            batch_times = []
            peak_memory = 0
            total_samples = 0
            
            # GPU预热
            with torch.no_grad():
                for x, y, timesteps in test_loader:
                    x = x.to(device)
                    x = x.permute(0, 3, 1, 2)
                    x = x.reshape(x.size(0), x.size(1), -1)
                    _ = model(x)
                    break
            
            # FLOPs计算 - 使用与实际推理相同的预处理流程
            sample_data = next(iter(test_loader))
            sample_x = sample_data[0][:1].to(device)  # 取第一个样本
            # 应用与推理相同的变换
            sample_x = sample_x.permute(0, 3, 1, 2)  
            sample_x = sample_x.reshape(sample_x.size(0), sample_x.size(1), -1)
            
            flops_total, _ = profile(model, inputs=(sample_x,), verbose=False)
            sample_batch_size = sample_x.size(0)
            flops_per_sample = flops_total / sample_batch_size
            
            total_inference_start = time.time()
        
        with torch.no_grad():
            for step, (x, y, timesteps) in enumerate(test_loader):
                if enable_profiling:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    batch_start = time.time()
                
                x = x.to(device)
                y = y.to(device)
                x = x.permute(0, 3, 1, 2)
                x = x.reshape(x.size(0), x.size(1), -1)
                y_, soh_ = model(x)
                
                if enable_profiling:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    batch_time = time.time() - batch_start
                    batch_times.append(batch_time)
                    total_samples += x.size(0)
                    
                    if torch.cuda.is_available():
                        current_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
                        peak_memory = max(peak_memory, current_memory)
                
                if soh_.dim() == 1:
                    soh_ = soh_.unsqueeze(0) if y_.shape[0] == 1 else soh_.reshape(y_.shape[0], -1)
                elif soh_.dim() == 2 and soh_.size(1) != 10:
                    soh_ = soh_.reshape(y_.shape[0], -1)
                y_pred.append(y_)
                y_true.append(y[:, 0])
                soh_pred.append(soh_)
                soh_true.append(y[:, 1:])
        
        if enable_profiling:
            total_inference_time = time.time() - total_inference_start
            avg_batch_time = np.mean(batch_times) * 1000
            throughput = total_samples / total_inference_time
            total_flops = flops_per_sample * total_samples
            
            print(f"\n{'='*60}")
            print(f"PINN Inference Performance Metrics")
            print(f"{'='*60}")
            print(f"Peak GPU Memory: {peak_memory:.2f} MB")
            print(f"Throughput: {throughput:.2f} samples/s")
            print(f"Avg Batch Time: {avg_batch_time:.2f} ms")
            print(f"Total FLOPs: {total_flops:.2e}")
            print(f"FLOPs per sample: {flops_per_sample:.2e}")
            print(f"{'='*60}\n")
            
            if save_csv:
                metrics = {
                    'model_name': self.model_name,
                    'peak_memory_mb': peak_memory,
                    'throughput_samples_per_s': throughput,
                    'avg_batch_time_ms': avg_batch_time,
                    'total_flops': total_flops,
                    'flops_per_sample': flops_per_sample,
                    'total_samples': total_samples,
                    'total_inference_time_s': total_inference_time
                }
                df = pd.DataFrame([metrics])
                csv_file = f'{self.model_name}_inference_metrics.csv'
                df.to_csv(csv_file, index=False)
                print(f"Inference metrics saved to {csv_file}")

        y_true = torch.cat(y_true, axis=0)
        y_pred = torch.cat(y_pred, axis=0)
        soh_true = torch.cat(soh_true, axis=0)
        soh_pred = torch.cat(soh_pred, axis=0)
        mse_loss = mean_squared_error(y_true.cpu().detach().numpy(), 
                                     y_pred.cpu().detach().numpy())
        
        return y_true, y_pred, mse_loss, soh_true, soh_pred


# ============= PatchTST Trainer (no data reshaping) =============
class PatchTSTTrainer:
    """
    Trainer for PatchTST model
    Input is already in [batch, seq_len, n_vars] format, no need for permute/reshape
    """
    def __init__(self, lr, n_epochs, device, patience, lamda, alpha, model_name):
        self.lr = lr
        self.n_epochs = n_epochs
        self.device = device
        self.patience = patience
        self.model_name = model_name
        self.lamda = lamda
        self.alpha = alpha

    def train(self, train_loader, valid_loader, model, load_model, save_metrics=True):
        model = model.to(self.device)
        device = self.device
        optimizer = optim.Adam(model.parameters(), lr=self.lr)
        model_name = self.model_name
        lamda = self.lamda
        alpha = self.alpha

        loss_fn = nn.MSELoss()
        early_stopping = EarlyStopping(self.patience, verbose=True)
        loss_fn.to(self.device)

        train_loss = []
        valid_loss = []
        total_loss = []
        memory_usage_data = []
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

                x = x.to(device)  # [batch, seq_len, n_vars] e.g., [256, 100, 40]
                y = y.to(device)
                
                # PatchTST直接接受[batch, seq_len, n_vars]格式，无需permute
                y_, soh_ = model(x)

                loss = lamda * loss_fn(y_.squeeze(), y[:, 0])

                for i in range(y.shape[1] - 1):
                    loss += loss_fn(soh_[:, i], y[:, i + 1]) * alpha[i]

                loss.backward()
                optimizer.step()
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
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

            gpu_memory_info = get_gpu_memory()
            cpu_memory_usage = get_cpu_memory()

            for gpu_info in gpu_memory_info:
                memory_usage_data.append([
                    epoch,
                    f"{cpu_memory_usage:.2f}",
                    gpu_info['id'],
                    f"{gpu_info['memory_used']:.2f}",
                    f"{gpu_info['memory_total']:.2f}",
                    f"{gpu_info['gpu_utilization']:.2f}"
                ])

            # Validation
            model.eval()
            y_true, y_pred = [], []
            with torch.no_grad():
                for step, (x, y) in enumerate(valid_loader):
                    x = x.to(device)
                    y = y.to(device)
                    y_, soh_ = model(x)

                    y_pred.append(y_)
                    y_true.append(y[:, 0])

            y_true = torch.cat(y_true, axis=0)
            y_pred = torch.cat(y_pred, axis=0)
            epoch_loss = mean_squared_error(y_true.cpu().detach().numpy(), y_pred.cpu().detach().numpy())
            valid_loss.append(epoch_loss)

            if self.n_epochs > 100:
                if (epoch % 100 == 0 and epoch != 0):
                    print('Epoch number : ', epoch)
                    print(f'-- "train" loss {train_loss[-1]:.4}', f'-- "valid" loss {epoch_loss:.4}',
                          f'-- "total" loss {losses:.4}')
            else:
                print(f'-- "train" loss {train_loss[-1]:.4}', f'-- "valid" loss {epoch_loss:.4}',
                      f'-- "total" loss {losses:.4}')

            early_stopping(epoch_loss, model, f'{model_name}_best.pt')
            if early_stopping.early_stop:
                break
                
            if (epoch + 1) % save_frequency == 0:
                save_memory_usage_to_csv(memory_usage_data, f'epoch_memory_usage-PatchTST.csv')

        if memory_usage_data:
            save_memory_usage_to_csv(memory_usage_data, f'epoch_memory_usage-PatchTST.csv')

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

            sample_x, _ = next(iter(test_loader))
            sample_x = sample_x.to(device)
            sample_batch_size = sample_x.size(0)
            flops_total, _ = profile(model, inputs=(sample_x,), verbose=False)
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
                
                # PatchTST直接接受[batch, seq_len, n_vars]格式
                y_, soh_ = model(x)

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
#

