import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import os, json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset, DataLoader
import warnings

warnings.filterwarnings('ignore')

# 设置matplotlib中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ---------------- 模型定义 ----------------
class ImprovedCNNMLPModel(nn.Module):
    def __init__(self, input_height=100, input_width=100, num_params=20):
        super().__init__()
        self.input_height = input_height
        self.input_width = input_width

        # 改进的CNN分支 - 增加深度和特征提取能力
        self.cnn_branch = nn.Sequential(
            # 第一层卷积块
            nn.Conv2d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 50x50

            # 第二层卷积块
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 25x25

            # 第三层卷积块
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # 改进的MLP分支 - 处理工艺参数
        self.param_encoder = nn.Sequential(
            nn.Linear(num_params, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )

        # 融合层 - 将CNN特征和参数特征融合
        self.fusion_layer = nn.Sequential(
            nn.Conv2d(64 + 512, 128, kernel_size=3, padding=1),  # 融合特征
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.2),

            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),

            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # 上采样层 - 恢复到原始尺寸
        self.upsampler = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 50x50
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 100x100
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),

            nn.Conv2d(8, 1, kernel_size=1),  # 输出层
        )

        # 残差连接的最终调整层
        self.residual_layer = nn.Conv2d(2, 1, kernel_size=1)

    def forward(self, temp_input, process_input):
        batch_size = temp_input.size(0)

        # CNN分支处理温度数据
        cnn_features = self.cnn_branch(temp_input)  # (B, 64, 25, 25)

        # MLP分支处理工艺参数
        param_features = self.param_encoder(process_input)  # (B, 512)

        # 修改融合方式：将MLP特征reshape并复制到每个像素点
        param_spatial = param_features.view(batch_size, 512, 1, 1).expand(batch_size, 512, 25, 25)

        # 在通道维度上拼接CNN特征和MLP特征
        fused_features = torch.cat((cnn_features, param_spatial), dim=1)

        # 应用融合层
        fused = self.fusion_layer(fused_features)

        # 上采样到原始尺寸
        output = self.upsampler(fused)

        # 添加残差连接
        residual_input = torch.cat([temp_input, output], dim=1)
        final_output = self.residual_layer(residual_input)

        return final_output


# ---------------- 数据集定义 ----------------
# ---------------- 改进的数据预处理 ----------------
class ImprovedCoolingDataset(Dataset):
    def __init__(self, base_path, normalize_method='standard'):
        self.before_tem_dir = os.path.join(base_path, "before_tem")
        self.after_tem_dir = os.path.join(base_path, "after_tem")
        self.param_dir = os.path.join(base_path, "process_parameters")
        self.normalize_method = normalize_method

        # 检查目录是否存在
        for dir_path in [self.before_tem_dir, self.after_tem_dir, self.param_dir]:
            if not os.path.exists(dir_path):
                raise FileNotFoundError(f"目录不存在: {dir_path}")

        self.ids = [f.replace(".xlsx", "") for f in os.listdir(self.before_tem_dir) if f.endswith('.xlsx')]
        if len(self.ids) == 0:
            raise ValueError("未找到有效的数据文件")

        # 预计算数据统计信息用于标准化
        self._compute_statistics()

    def _compute_statistics(self):
        """计算数据集的统计信息"""
        temp_values = []
        param_values = []

        for plate_id in self.ids[:min(50, len(self.ids))]:  # 使用前50个样本计算统计
            try:
                before = pd.read_excel(os.path.join(self.before_tem_dir, f"{plate_id}.xlsx"), header=None).values
                after = pd.read_excel(os.path.join(self.after_tem_dir, f"{plate_id}.xlsx"), header=None).values

                with open(os.path.join(self.param_dir, f"{plate_id}.json"), "r", encoding='utf-8') as f:
                    params = list(json.load(f).values())

                temp_values.extend([before.flatten(), after.flatten()])
                param_values.append(params[:20])

            except Exception as e:
                continue

        # 温度数据统计
        all_temps = np.concatenate(temp_values)
        self.temp_mean = np.mean(all_temps)
        self.temp_std = np.std(all_temps)
        self.temp_min = np.min(all_temps)
        self.temp_max = np.max(all_temps)

        # 参数数据统计
        all_params = np.array(param_values)
        self.param_mean = np.mean(all_params, axis=0)
        self.param_std = np.std(all_params, axis=0)
        self.param_min = np.min(all_params, axis=0)
        self.param_max = np.max(all_params, axis=0)

        st.info(f"数据统计完成 - 温度范围: [{self.temp_min:.2f}, {self.temp_max:.2f}]")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        plate_id = self.ids[idx]
        return self._load_sample_improved(plate_id)

    def _load_sample_improved(self, plate_id):
        """改进的样本加载函数"""
        try:
            before = pd.read_excel(os.path.join(self.before_tem_dir, f"{plate_id}.xlsx"), header=None).values
            after = pd.read_excel(os.path.join(self.after_tem_dir, f"{plate_id}.xlsx"), header=None).values

            with open(os.path.join(self.param_dir, f"{plate_id}.json"), "r", encoding='utf-8') as f:
                params = list(json.load(f).values())

            # 确保数据形状正确
            if before.shape != (100, 100):
                before = np.resize(before, (100, 100))
            if after.shape != (100, 100):
                after = np.resize(after, (100, 100))

            # 改进的标准化方法
            if self.normalize_method == 'minmax':
                before_normalized = (before - self.temp_min) / (self.temp_max - self.temp_min + 1e-8)
                after_normalized = (after - self.temp_min) / (self.temp_max - self.temp_min + 1e-8)
            else:  # standard
                before_normalized = (before - self.temp_mean) / (self.temp_std + 1e-8)
                after_normalized = (after - self.temp_mean) / (self.temp_std + 1e-8)

            # 参数标准化
            params_array = np.array(params[:20])
            params_normalized = (params_array - self.param_mean) / (self.param_std + 1e-8)

            # 转换为张量
            before_tensor = torch.tensor(before_normalized, dtype=torch.float32).unsqueeze(0)
            after_tensor = torch.tensor(after_normalized, dtype=torch.float32).unsqueeze(0)
            param_tensor = torch.tensor(params_normalized, dtype=torch.float32)

            return before_tensor, param_tensor, after_tensor

        except Exception as e:
            st.error(f"加载样本 {plate_id} 时出错: {str(e)}")
            raise e


# ----------- 加载单个样本 ---------------
def load_sample(before_dir, after_dir, param_dir, plate_id):
    try:
        before = pd.read_excel(os.path.join(before_dir, f"{plate_id}.xlsx"), header=None).values
        after = pd.read_excel(os.path.join(after_dir, f"{plate_id}.xlsx"), header=None).values

        with open(os.path.join(param_dir, f"{plate_id}.json"), "r", encoding='utf-8') as f:
            params = list(json.load(f).values())

        # 确保数据形状正确
        if before.shape != (100, 100):
            st.warning(f"样本 {plate_id} 的before_tem形状为 {before.shape}，将调整为 (100, 100)")
            before = np.resize(before, (100, 100))

        if after.shape != (100, 100):
            st.warning(f"样本 {plate_id} 的after_tem形状为 {after.shape}，将调整为 (100, 100)")
            after = np.resize(after, (100, 100))

        # 温度数据归一化到合理范围
        before_tensor = torch.tensor(before, dtype=torch.float32).unsqueeze(0) / 1000.0
        after_tensor = torch.tensor(after, dtype=torch.float32).unsqueeze(0) / 1000.0

        # 工艺参数标准化
        param_tensor = torch.tensor(params[:20], dtype=torch.float32)  # 确保只取前20个参数
        param_tensor = (param_tensor - param_tensor.mean()) / (param_tensor.std() + 1e-8)

        return before_tensor, param_tensor, after_tensor

    except Exception as e:
        st.error(f"加载样本 {plate_id} 时出错: {str(e)}")
        raise e


# ---------------- 网格搜索参数调优 ----------------
def grid_search_hyperparameters(data_path, param_grid, max_epochs=20):
    """网格搜索最佳超参数"""
    dataset = ImprovedCoolingDataset(data_path)

    # 划分训练集和验证集
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    best_params = None
    best_score = float('inf')
    results = []

    progress_bar = st.progress(0)
    status_text = st.empty()

    grid = list(ParameterGrid(param_grid))

    for i, params in enumerate(grid):
        status_text.text(f"测试参数组合 {i + 1}/{len(grid)}: {params}")

        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=params['batch_size'], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=params['batch_size'], shuffle=False)

        # 创建模型
        model = ImprovedCNNMLPModel()
        optimizer = optim.Adam(model.parameters(), lr=params['lr'])
        criterion = nn.MSELoss()

        # 训练模型
        model.train()
        for epoch in range(max_epochs):
            epoch_loss = 0
            for temp_in, process_in, target in train_loader:
                optimizer.zero_grad()
                output = model(temp_in, process_in)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(train_loader)
            if (epoch + 1) % 5 == 0 or epoch == max_epochs - 1:
                st.info(f"[参数组合 {i + 1}/{len(grid)}] Epoch {epoch + 1}/{max_epochs} - 平均训练损失: {avg_loss:.6f}")

        # 验证模型
        model.eval()
        val_losses = []
        with torch.no_grad():
            for temp_in, process_in, target in val_loader:
                output = model(temp_in, process_in)
                loss = criterion(output, target)
                val_losses.append(loss.item())

        avg_val_loss = np.mean(val_losses)
        results.append({**params, 'val_loss': avg_val_loss})

        if avg_val_loss < best_score:
            best_score = avg_val_loss
            best_params = params

        progress_bar.progress((i + 1) / len(grid))

    status_text.text("网格搜索完成！")
    return best_params, results


# ---------------- 模型训练函数 ----------------
# ---------------- 改进的训练函数 ----------------
def train_improved_model(data_path, epoch_count=50, batch_size=16, lr=1e-4,
                         weight_decay=1e-4, scheduler_step=10, scheduler_gamma=0.5):
    """改进的模型训练函数"""

    # 使用改进的数据集
    dataset = ImprovedCoolingDataset(data_path, normalize_method='standard')

    # 划分训练集和验证集
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # 使用改进的模型
    model = ImprovedCNNMLPModel()

    # 改进的优化器和学习率调度
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_step, gamma=scheduler_gamma)

    # 改进的损失函数 - 组合损失
    mse_criterion = nn.MSELoss()
    l1_criterion = nn.L1Loss()

    def combined_loss(pred, target, alpha=0.7):
        mse_loss = mse_criterion(pred, target)
        l1_loss = l1_criterion(pred, target)
        return alpha * mse_loss + (1 - alpha) * l1_loss

    # 早停机制
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0

    # 用于记录训练过程
    train_losses = []
    val_losses = []
    learning_rates = []

    # 创建进度条
    progress_bar = st.progress(0)
    status_text = st.empty()
    loss_chart = st.empty()

    model.train()
    for epoch in range(epoch_count):
        epoch_train_loss = 0
        total_batches = len(train_loader)

        for batch_idx, (temp_in, process_in, target) in enumerate(train_loader):
            # 确保输入张量的形状正确
            print("temp_in shape:", temp_in.shape)  # 打印形状, 应该是 (B, 1, 100, 100)
            print("process_in shape:", process_in.shape)  # 打印形状, 应该是 (B, 20)
            print("target shape:", target.shape)  # 打印形状, 应该是 (B, 1, 100, 100)

            optimizer.zero_grad()

            # 前向传播
            output = model(temp_in, process_in)

            # 计算组合损失
            loss = combined_loss(output, target)

            # 反向传播
            loss.backward()

            # 梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            epoch_train_loss += loss.item()

            # 显示训练进度
            if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == total_batches:
                current_lr = optimizer.param_groups[0]['lr']
                st.info(
                    f"[Epoch {epoch + 1}/{epoch_count}] Batch {batch_idx + 1}/{total_batches} - Loss: {loss.item():.6f} - LR: {current_lr:.2e}")

        avg_train_loss = epoch_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # 更新学习率
        scheduler.step()
        learning_rates.append(optimizer.param_groups[0]['lr'])

        # 验证阶段
        model.eval()
        epoch_val_loss = 0
        with torch.no_grad():
            for temp_in, process_in, target in val_loader:
                output = model(temp_in, process_in)
                loss = combined_loss(output, target)
                epoch_val_loss += loss.item()

        avg_val_loss = epoch_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        # 早停检查
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), "best_model_checkpoint.pt")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            st.info(f"早停触发！在第 {epoch + 1} 轮停止训练")
            break

        model.train()

        # 更新进度和显示
        progress = (epoch + 1) / epoch_count
        progress_bar.progress(min(progress, 1.0))
        status_text.text(
            f"Epoch {epoch + 1}/{epoch_count} - 训练: {avg_train_loss:.6f}, 验证: {avg_val_loss:.6f}, 最佳: {best_val_loss:.6f}")

        # 实时绘制损失曲线
        if epoch % 5 == 0 or epoch == epoch_count - 1:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

            # 损失曲线
            ax1.plot(train_losses, label='训练损失', color='blue', linewidth=2)
            ax1.plot(val_losses, label='验证损失', color='red', linewidth=2)
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title('训练过程损失曲线')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # 学习率曲线
            ax2.plot(learning_rates, label='学习率', color='green', linewidth=2)
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Learning Rate')
            ax2.set_title('学习率变化')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            ax2.set_yscale('log')

            plt.tight_layout()
            loss_chart.pyplot(fig)
            plt.close()

    # 加载最佳模型进行最终评估
    model.load_state_dict(torch.load("best_model_checkpoint.pt"))
    model.eval()

    # 最终评估
    all_preds, all_trues = [], []
    with torch.no_grad():
        for temp_in, process_in, target in DataLoader(dataset, batch_size=batch_size):
            output = model(temp_in, process_in)
            all_preds.append(output.reshape(output.size(0), -1).cpu().numpy())
            all_trues.append(target.reshape(target.size(0), -1).cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_trues = np.concatenate(all_trues, axis=0)

    # 计算反标准化后的真实误差
    temp_std = dataset.temp_std
    temp_mean = dataset.temp_mean

    # 反标准化
    all_preds_denorm = all_preds * temp_std + temp_mean
    all_trues_denorm = all_trues * temp_std + temp_mean

    metrics = {
        "MSE": float(mean_squared_error(all_trues_denorm, all_preds_denorm)),
        "MAE": float(mean_absolute_error(all_trues_denorm, all_preds_denorm)),
        "R²": float(r2_score(all_trues_denorm, all_preds_denorm)),
        "标准化MSE": float(mean_squared_error(all_trues, all_preds)),
        "标准化MAE": float(mean_absolute_error(all_trues, all_preds)),
        "标准化R²": float(r2_score(all_trues, all_preds))
    }

    return model, metrics, train_losses, val_losses

def plot_temperature_map(tensor, title, cmap="viridis"):
    """
    绘制温度分布图,采用类似 plot_exit_temperature 的等高线图逻辑。
    输入输出逻辑和数据类型保持不变。
    """
    fig, ax1 = plt.subplots(figsize=(20, 10))  # 增大图像尺寸

    if isinstance(tensor, torch.Tensor):
        data_np = tensor.squeeze().cpu().numpy()
    else:
        data_np = np.squeeze(np.asarray(tensor))  # 确保为 NumPy 数组

    if data_np.ndim != 2:
        print(f"错误：输入数据在 squeeze 后不是二维的,形状为 {data_np.shape}。无法绘制等高线图。")
        plt.close(fig)
        return fig

    # 转换为 Pandas DataFrame 以使用 iloc-based 转换
    df = pd.DataFrame(data_np)

    # 获取数据的维度
    num_length_sections = df.shape[0]
    num_width_sections = df.shape[1]

    # 为绘图准备坐标
    x_coords = np.linspace(num_length_sections, 0, num_length_sections)
    y_coords = np.linspace(0, num_width_sections, num_width_sections)
    X, Y = np.meshgrid(x_coords, y_coords)

    # 转换温度数据以适应网格和绘图方向
    temp_to_plot = df.iloc[::-1].values.T

    # 固定温度范围 (from plot_exit_temperature logic)
    vmin, vmax = -1, 1

    # 创建等温填充图,使用更高质量的插值方法
    contour_plot = ax1.contourf(
        X, Y, temp_to_plot,
        levels=np.linspace(vmin, vmax, 30),  # 增加等值线数量
        cmap=cmap,  # 使用更平滑的颜色映射
        vmin=vmin,
        vmax=vmax,
        extend="both",
        interpolation='bicubic'  # 使用双三次插值
    )

    # 添加等温线
    contour_lines = ax1.contour(
        X, Y, temp_to_plot,
        levels=np.linspace(vmin, vmax, 15),
        colors="black",
        linewidths=0.5,
        alpha=0.5
    )

    # 为等温线添加标签
    ax1.clabel(contour_lines, inline=True, fontsize=12, fmt="%1.0f")

    # 设置坐标轴
    ax1.set_xlim(num_length_sections, 0)
    ax1.set_ylim(0, num_width_sections)
    ax1.set_xlabel("length", fontsize=14)
    ax1.set_ylabel("width", fontsize=14)

    # 使用传入的 title 参数
    ax1.set_title(title, fontsize=16)
    ax1.tick_params(axis='both', which='major', labelsize=12)

    # 调整布局
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    return fig


def plot_residual_map(true_tensor, pred_tensor, title="温度差异图（残差图）"):
    """绘制残差图"""
    if isinstance(true_tensor, torch.Tensor):
        true_data = true_tensor.squeeze().cpu().numpy()
    else:
        true_data = true_tensor

    if isinstance(pred_tensor, torch.Tensor):
        pred_data = pred_tensor.squeeze().cpu().numpy()
    else:
        pred_data = pred_tensor

    residual = true_data - pred_data

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 残差分布图
    vmin, vmax = np.min(residual), np.max(residual)
    im1 = ax1.imshow(residual, cmap='RdYlBu', vmin=vmin, vmax=vmax, aspect='auto')
    ax1.set_title('残差分布图', fontsize=14, fontweight='bold')
    ax1.set_xticks(np.arange(0, residual.shape[1], 5))
    ax1.set_yticks(np.arange(0, residual.shape[0], 5))
    ax1.grid(True, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    plt.colorbar(im1, ax=ax1, shrink=0.8)

    # 残差直方图
    ax2.hist(residual.flatten(), bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax2.set_title('残差分布直方图', fontsize=14, fontweight='bold')
    ax2.set_xlabel('残差值')
    ax2.set_ylabel('频次')
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_performance_metrics(metrics_list, labels):
    """绘制性能指标对比图"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    metric_names = ['MSE', 'MAE', 'R²']
    colors = ['red', 'green', 'blue']

    for i, metric in enumerate(metric_names):
        values = [m[metric] for m in metrics_list]
        axes[i].bar(labels, values, color=colors[i], alpha=0.7)
        axes[i].set_title(f'{metric} 对比', fontweight='bold')
        axes[i].set_ylabel(metric)
        for j, v in enumerate(values):
            axes[i].text(j, v, f'{v:.4f}', ha='center', va='bottom')

    plt.tight_layout()
    return fig


def plot_prediction_scatter(true_values, pred_values):
    """绘制预测值vs真实值散点图"""
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(true_values.flatten(), pred_values.flatten(), alpha=0.5, s=1)

    # 绘制理想预测线 y=x
    min_val = min(true_values.min(), pred_values.min())
    max_val = max(true_values.max(), pred_values.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='理想预测线')

    ax.set_xlabel('真实值')
    ax.set_ylabel('预测值')
    ax.set_title('预测值 vs 真实值散点图')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 计算R²
    # r2 = r2_score(true_values.flatten(), pred_values.flatten())
    r2 = r2_score(true_values, pred_values)
    ax.text(0.05, 0.95, f'$R^2$ = {r2:.4f}', transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    return fig


# ---------------- Streamlit 页面 ----------------
st.set_page_config(page_title="水冷预测模型系统", layout="wide")
st.title("🌡️ 水冷温度预测系统")

# 侧边栏
with st.sidebar:
    st.header("📋 系统信息")
    st.info("""
    **功能概览:**
    - 🚀 模型训练与调优
    - 📊 性能评估与可视化  
    - 🔍 单样本预测分析
    - 📈 残差分析
    - ⚙️ 自动参数调优
    """)

    st.header("📝 数据要求")
    st.write("""
    **目录结构:**
    ```
    data_path/
    ├── before_tem/
    ├── after_tem/
    └── process_parameters/
    ```
    """)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🚀 模型训练", "📁 模型加载与测试", "🔍 单张预测展示", "⚙️ 自动调参", "🔥 改进训练"])
with tab1:
    st.header("🚀 模型训练")

    col1, col2 = st.columns([2, 1])

    with col1:
        data_path = st.text_input("📂 数据路径（需含 before_tem, after_tem, process_parameters）")

        if data_path and os.path.exists(data_path):
            try:
                dataset = ImprovedCoolingDataset(data_path)
                st.success(f"✅ 数据加载成功！共发现 {len(dataset)} 个样本")
            except Exception as e:
                st.error(f"❌ 数据加载失败: {str(e)}")
                dataset = None
        else:
            dataset = None

    with col2:
        if dataset:
            st.info(f"**数据集信息:**\n\n📊 样本数量: {len(dataset)}")

    if dataset is not None:
        st.subheader("🔧 训练参数设置")

        col1, col2, col3 = st.columns(3)
        with col1:
            epochs = st.slider("训练轮数", 5, 100, 20)
        with col2:
            batch_size = st.selectbox("Batch Size", [4, 8, 16, 32], index=1)
        with col3:
            learning_rate = st.selectbox("学习率", [1e-4, 5e-4, 1e-3, 5e-3], index=2)

        if st.button("🚀 开始训练", type="primary"):
            with st.spinner("训练中，请耐心等待..."):
                try:
                    model, metrics, train_losses, val_losses = train_improved_model(
                        data_path, epochs, batch_size, learning_rate
                    )
                    torch.save(model.state_dict(), "trained_model.pt")

                    st.success("🎉 训练完成！")

                    # 显示性能指标
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("MSE", f"{metrics['MSE']:.6f}")
                    with col2:
                        st.metric("MAE", f"{metrics['MAE']:.6f}")
                    with col3:
                        st.metric("R²", f"{metrics['R²']:.6f}")

                    # 最终损失曲线
                    st.subheader("📈 最终训练曲线")
                    fig, ax = plt.subplots(figsize=(12, 6))
                    ax.plot(train_losses, label='训练损失', color='blue', linewidth=2)
                    ax.plot(val_losses, label='验证损失', color='red', linewidth=2)
                    ax.set_xlabel('Epoch')
                    ax.set_ylabel('Loss')
                    ax.set_title('训练过程损失曲线')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)

                    # 提供下载
                    with open("trained_model.pt", "rb") as f:
                        st.download_button(
                            "📥 下载训练好的模型",
                            f,
                            "trained_model.pt",
                            mime="application/octet-stream"
                        )

                except Exception as e:
                    st.error(f"❌ 训练过程中出现错误: {str(e)}")

with tab2:
    st.header("📁 加载已有模型并测试")

    col1, col2 = st.columns(2)

    with col1:
        uploaded_model = st.file_uploader("📤 上传 `.pt` 模型文件", type=["pt"])

    with col2:
        test_path = st.text_input("📂 测试数据路径")

    if uploaded_model and test_path and os.path.exists(test_path):
        try:
            # 保存上传的模型
            with open("temp_model.pt", "wb") as f:
                f.write(uploaded_model.read())

            # 加载模型
            model = ImprovedCNNMLPModel()
            model.load_state_dict(torch.load("temp_model.pt", map_location='cpu'))
            model.eval()

            # 加载测试数据
            dataset = ImprovedCoolingDataset(test_path)
            loader = DataLoader(dataset, batch_size=8)

            st.success(f"✅ 模型加载成功！测试数据: {len(dataset)} 个样本")

            if st.button("🧪 开始测试", type="primary"):
                with st.spinner("测试中..."):
                    # preds, trues = [], []
                    # with torch.no_grad():
                    #     for temp_in, process_in, target in loader:
                    #         out = model(temp_in, process_in)
                    #         preds.append(out.reshape(out.size(0), -1).cpu().numpy())
                    #         trues.append(target.reshape(target.size(0), -1).cpu().numpy())
                    #
                    # preds = np.concatenate(preds)
                    # trues = np.concatenate(trues)
                    #
                    # # 计算指标
                    # mse = mean_squared_error(trues, preds)
                    # mae = mean_absolute_error(trues, preds)
                    # r2 = r2_score(trues, preds)
                    # 是否使用 CUDA
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    model.to(device)
                    model.eval()

                    # 用于收集所有预测值与真实值
                    preds, trues = [], []

                    with torch.no_grad():
                        for temp_in, process_in, target in loader:
                            # 数据搬到 GPU 上
                            temp_in = temp_in.to(device)
                            process_in = process_in.to(device)
                            target = target.to(device)

                            # 模型预测
                            out = model(temp_in, process_in)

                            # 转为 CPU，并展平为 [batch_size, -1]，再转为 numpy
                            preds.append(out.reshape(out.size(0), -1).cpu().numpy())
                            trues.append(target.reshape(target.size(0), -1).cpu().numpy())

                    # 拼接所有 batch 得到 [num_samples, features]
                    preds = np.concatenate(preds, axis=0)
                    trues = np.concatenate(trues, axis=0)

                    # ⚙️ 步骤 1：归一化处理（以训练集的范围归一化）
                    scaler = MinMaxScaler()
                    trues_norm = scaler.fit_transform(trues)
                    preds_norm = scaler.transform(preds)

                    # ⚙️ 步骤 2：按样本对每一行求平均（取特征均值）
                    trues_mean = np.mean(trues_norm, axis=0)
                    preds_mean = np.mean(preds_norm, axis=0)


                    # ⚙️ 步骤 3：计算评价指标（基于样本均值）
                    mse = mean_squared_error(trues_mean, preds_mean)
                    mae = mean_absolute_error(trues_mean, preds_mean)
                    r2 = r2_score(trues_mean, preds_mean)

                    st.subheader("📊 测试结果")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("MSE", f"{mse:.6f}")
                    with col2:
                        st.metric("MAE", f"{mae:.6f}")
                    with col3:
                        st.metric("R²", f"{r2:.6f}")

                    # 绘制预测散点图
                    st.subheader("📈 预测效果可视化")
                    fig = plot_prediction_scatter(trues, preds)
                    st.pyplot(fig)

        except Exception as e:
            st.error(f"❌ 模型测试失败: {str(e)}")

with tab3:
    st.header("🔍 单张样本预测可视化")

    vis_data_path = st.text_input("📂 数据路径（用于可视化）")

    if vis_data_path and os.path.exists(vis_data_path):
        try:
            before_dir = os.path.join(vis_data_path, "before_tem")
            if os.path.exists(before_dir):
                ids = [f.replace(".xlsx", "") for f in os.listdir(before_dir) if f.endswith('.xlsx')]

                col1, col2 = st.columns(2)
                with col1:
                    selected_id = st.selectbox("选择样本 ID", ids)
                with col2:
                    model_file = st.file_uploader("📤 上传模型文件", type=["pt"], key="vis_model")

                if selected_id and model_file:
                    # 保存并加载模型
                    with open("temp_vis_model.pt", "wb") as f:
                        f.write(model_file.read())

                    model = ImprovedCNNMLPModel()
                    model.load_state_dict(torch.load("temp_vis_model.pt", map_location='cpu'))
                    model.eval()

                    # 加载样本数据
                    before, params, after = load_sample(
                        os.path.join(vis_data_path, "before_tem"),
                        os.path.join(vis_data_path, "after_tem"),
                        os.path.join(vis_data_path, "process_parameters"),
                        selected_id
                    )

                    # 预测
                    with torch.no_grad():
                        pred = model(before.unsqueeze(0), params.unsqueeze(0))[0]

                    st.subheader(f"📊 样本 {selected_id} 预测结果")

                    # 显示三个温度图
                    col1, col2 = st.columns(2)

                    with col1:
                        st.pyplot(plot_temperature_map(pred, "预测水冷后温度图"))

                    with col2:
                        st.pyplot(plot_temperature_map(after, "实际水冷后温度图"))


                    # 残差分析
                    st.subheader("残差分析")
                    residual_fig = plot_residual_map(after, pred)
                    st.pyplot(residual_fig)

                    # 单样本误差指标
                    after_flat = after.reshape(-1).cpu().numpy()
                    pred_flat = pred.reshape(-1).cpu().numpy()

                    sample_mse = mean_squared_error(after_flat, pred_flat)
                    sample_mae = mean_absolute_error(after_flat, pred_flat)
                    sample_r2 = r2_score(after_flat, pred_flat)

                    st.subheader("🔍 单样本误差指标")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("MSE", f"{sample_mse:.6f}")
                    with col2:
                        st.metric("MAE", f"{sample_mae:.6f}")
                    with col3:
                        st.metric("R²", f"{sample_r2:.6f}")

        except Exception as e:
            st.error(f"❌ 可视化过程中出现错误: {str(e)}")

with tab4:
    st.header("⚙️ 自动参数调优")
    st.info("使用网格搜索自动寻找最佳超参数组合")

    tune_data_path = st.text_input("📂 调优数据路径")

    if tune_data_path and os.path.exists(tune_data_path):
        st.subheader("🔧 参数搜索空间")

        col1, col2 = st.columns(2)
        with col1:
            lr_options = st.multiselect(
                "学习率选项",
                [1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
                default=[1e-4, 1e-3, 5e-3]
            )
            batch_options = st.multiselect(
                "批次大小选项",
                [4, 8, 16, 32],
                default=[8, 16]
            )

        with col2:
            max_epochs = st.slider("每组参数最大训练轮数", 10, 50, 20)

        param_grid = {
            'lr': lr_options,
            'batch_size': batch_options
        }

        if lr_options and batch_options:
            total_combinations = len(lr_options) * len(batch_options)
            st.info(f"将测试 {total_combinations} 种参数组合")

            if st.button("🚀 开始自动调参", type="primary"):
                with st.spinner("正在进行参数调优..."):
                    try:
                        best_params, all_results = grid_search_hyperparameters(
                            tune_data_path, param_grid, max_epochs
                        )

                        st.success("🎉 参数调优完成！")

                        # 显示最佳参数
                        st.subheader("🏆 最佳参数")

                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("最佳学习率", f"{best_params['lr']}")
                        with col2:
                            st.metric("最佳批次大小", f"{best_params['batch_size']}")
                        with col3:
                            st.metric("最佳验证损失", f"{min([r['val_loss'] for r in all_results]):.6f}")

                        # 显示所有结果的对比
                        st.subheader("📊 参数调优结果对比")
                        results_df = pd.DataFrame(all_results)
                        results_df = results_df.sort_values('val_loss')

                        # 创建结果表格
                        st.dataframe(
                            results_df.style.highlight_min(subset=['val_loss'], color='lightgreen'),
                            use_container_width=True
                        )

                        # 绘制参数对比图
                        if len(all_results) > 1:
                            fig, axes = plt.subplots(1, 2, figsize=(15, 6))

                            # 学习率 vs 验证损失
                            lr_groups = results_df.groupby('lr')['val_loss'].mean()
                            axes[0].bar(range(len(lr_groups)), lr_groups.values,
                                        color='skyblue', alpha=0.7)
                            axes[0].set_xlabel('学习率')
                            axes[0].set_ylabel('平均验证损失')
                            axes[0].set_title('学习率对模型性能的影响')
                            axes[0].set_xticks(range(len(lr_groups)))
                            axes[0].set_xticklabels([f'{lr:.0e}' for lr in lr_groups.index])

                            # 批次大小 vs 验证损失
                            batch_groups = results_df.groupby('batch_size')['val_loss'].mean()
                            axes[1].bar(range(len(batch_groups)), batch_groups.values,
                                        color='lightcoral', alpha=0.7)
                            axes[1].set_xlabel('批次大小')
                            axes[1].set_ylabel('平均验证损失')
                            axes[1].set_title('批次大小对模型性能的影响')
                            axes[1].set_xticks(range(len(batch_groups)))
                            axes[1].set_xticklabels(batch_groups.index)

                            plt.tight_layout()
                            st.pyplot(fig)

                        # 使用最佳参数训练最终模型
                        st.subheader("🚀 使用最佳参数训练最终模型")
                        if st.button("训练最终模型", type="primary"):
                            with st.spinner("使用最佳参数训练最终模型..."):
                                final_model, final_metrics, train_losses, val_losses = train_improved_model(
                                    tune_data_path,
                                    epoch_count=50,  # 使用更多轮次训练最终模型
                                    batch_size=best_params['batch_size'],
                                    lr=best_params['lr']
                                )

                                torch.save(final_model.state_dict(), "best_tuned_model.pt")
                                st.success("🎉 最终模型训练完成！")

                                # 显示最终性能
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("最终 MSE", f"{final_metrics['MSE']:.6f}")
                                with col2:
                                    st.metric("最终 MAE", f"{final_metrics['MAE']:.6f}")
                                with col3:
                                    st.metric("最终 R²", f"{final_metrics['R²']:.6f}")

                                # 提供下载
                                with open("best_tuned_model.pt", "rb") as f:
                                    st.download_button(
                                        "📥 下载调优后的最佳模型",
                                        f,
                                        "best_tuned_model.pt",
                                        mime="application/octet-stream"
                                    )

                    except Exception as e:
                        st.error(f"❌ 参数调优失败: {str(e)}")
        else:
            st.warning("⚠️ 请至少选择一个学习率和一个批次大小选项")

with tab5:
    st.header("🚀 改进模型训练")
    st.info("使用深度改进的CNN+MLP架构，包含批量标准化、残差连接、早停机制等")

    col1, col2 = st.columns([2, 1])

    with col1:
        data_path = st.text_input("📂 数据路径", key="improved_path")

        if data_path and os.path.exists(data_path):
            try:
                dataset = ImprovedCoolingDataset(data_path)
                st.success(f"✅ 数据加载成功！共发现 {len(dataset)} 个样本")
            except Exception as e:
                st.error(f"❌ 数据加载失败: {str(e)}")
                dataset = None
        else:
            dataset = None

    with col2:
        if dataset:
            st.info(f"**改进数据集信息:**\n\n📊 样本数量: {len(dataset)}")

    if dataset is not None:
        st.subheader("🔧 改进训练参数设置")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            epochs = st.slider("训练轮数", 20, 200, 50)
        with col2:
            batch_size = st.selectbox("Batch Size", [8, 16, 32, 64], index=1)
        with col3:
            learning_rate = st.selectbox("初始学习率", [1e-5, 5e-5, 1e-4, 5e-4], index=2)
        with col4:
            weight_decay = st.selectbox("权重衰减", [1e-5, 1e-4, 1e-3], index=1)

        col1, col2 = st.columns(2)
        with col1:
            scheduler_step = st.slider("学习率衰减步长", 5, 20, 10)
        with col2:
            scheduler_gamma = st.slider("学习率衰减系数", 0.1, 0.9, 0.5)

        if st.button("🚀 开始改进训练", type="primary", key="improved_train"):
            with st.spinner("改进模型训练中，请耐心等待..."):
                try:
                    model, metrics, train_losses, val_losses = train_improved_model(
                        data_path, epochs, batch_size, learning_rate,
                        weight_decay, scheduler_step, scheduler_gamma
                    )
                    torch.save(model.state_dict(), "improved_trained_model.pt")

                    st.success("🎉 改进训练完成！")

                    # 显示性能指标对比
                    st.subheader("📊 性能指标对比")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("真实MSE", f"{metrics['MSE']:.2f}")
                        st.metric("标准化MSE", f"{metrics['标准化MSE']:.6f}")
                    with col2:
                        st.metric("真实MAE", f"{metrics['MAE']:.2f}")
                        st.metric("标准化MAE", f"{metrics['标准化MAE']:.6f}")
                    with col3:
                        st.metric("真实R²", f"{metrics['R²']:.6f}")
                        st.metric("标准化R²", f"{metrics['标准化R²']:.6f}")

                    # 提供模型下载
                    with open("improved_trained_model.pt", "rb") as f:
                        st.download_button(
                            "📥 下载改进训练的模型",
                            f,
                            "improved_trained_model.pt",
                            mime="application/octet-stream"
                        )

                except Exception as e:
                    st.error(f"❌ 改进训练过程中出现错误: {str(e)}")
                    import traceback

                    st.error(traceback.format_exc())

# ---------------- 页面底部信息 ----------------
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
   <h4>🌡️ 水冷温度预测系统</h4>
   <p>基于CNN+MLP混合神经网络的工业水冷温度预测系统</p>
   <p><strong>主要功能:</strong> 模型训练 | 性能评估 | 预测可视化 | 残差分析 | 自动调参</p>
</div>
""", unsafe_allow_html=True)

# 添加一些实用的辅助功能
with st.expander("💡 使用提示"):
    st.markdown("""
   ### 📋 系统使用指南

   **1. 数据准备**
   - 确保数据目录包含训练数据
   - 确保数据格式正确
   - 确保工艺参数数据格式正确

   **2. 模型训练建议**
   - 初次训练建议使用较小的epoch数(10-20)进行快速验证
   - 批次大小建议从8开始，根据内存情况调整
   - 学习率建议从1e-3开始尝试

   **3. 性能评估**
   - MSE越小越好，表示预测误差小
   - MAE更直观，表示平均绝对误差
   - R²越接近1越好，表示模型拟合度高

   **4. 自动调参**
   - 建议先用小数据集进行参数搜索
   - 搜索完成后用最佳参数训练最终模型
   - 可以根据计算资源调整搜索空间大小

   **5. 问题排查**
   - 如果出现内存不足，请减小批次大小
   - 如果训练过慢，可以减少epoch数或使用GPU
   - 数据加载错误请检查文件路径和格式
   """)

with st.expander("📊 性能指标说明"):
    st.markdown("""
   ### 📈 评估指标详解

   **MSE (均方误差)**
   - 计算公式：MSE = Σ(y_true - y_pred)² / n
   - 数值越小越好，对异常值敏感
   - 单位与原数据单位的平方相同

   **MAE (平均绝对误差)**  
   - 计算公式：MAE = Σ|y_true - y_pred| / n
   - 数值越小越好，更直观易懂
   - 单位与原数据单位相同

   **R² (决定系数)**
   - 取值范围：(-∞, 1]，越接近1越好
   - R² = 1 表示完美预测
   - R² = 0 表示模型效果等同于使用均值预测
   - R² < 0 表示模型比使用均值预测还差

   **残差分析**
   - 残差 = 真实值 - 预测值
   - 理想情况下残差应随机分布，无明显模式
   - 残差直方图应接近正态分布
   """)

# 添加系统状态监控
if st.sidebar.button("🔍 系统状态检查"):
    st.sidebar.markdown("### 💻 系统状态")

    # 检查PyTorch
    try:
        import torch

        st.sidebar.success(f"✅ PyTorch: {torch.__version__}")
        if torch.cuda.is_available():
            st.sidebar.success(f"✅ CUDA可用: {torch.cuda.get_device_name()}")
        else:
            st.sidebar.info("ℹ️ 使用CPU模式")
    except:
        st.sidebar.error("❌ PyTorch未正确安装")

    # 检查其他依赖
    try:
        import sklearn

        st.sidebar.success(f"✅ Scikit-learn: {sklearn.__version__}")
    except:
        st.sidebar.error("❌ Scikit-learn未安装")

    try:
        import pandas as pd

        st.sidebar.success(f"✅ Pandas: {pd.__version__}")
    except:
        st.sidebar.error("❌ Pandas未安装")

    # 内存使用情况
    try:
        import psutil

        memory = psutil.virtual_memory()
        st.sidebar.info(f"💾 内存使用: {memory.percent}%")
    except:
        st.sidebar.info("💾 无法获取内存信息")