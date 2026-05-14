# IMU 航位推算原型（IMU Dead Reckoning）

利用低成本 MEMS IMU（三轴加速度 + 三轴角速度）和车速信号，在 GNSS 信号丢失场景（隧道、地下停车场等）下持续推算车辆位置和航向。

**参考架构**：[ai-imu-dr](https://github.com/mbrossar/ai-imu-dr)（Brossard et al., IEEE T-IV 2020）—— 1D CNN 自适应噪声协方差 + EKF 状态积分。

## 项目结构

```
train/
├── config.py                  # 全局配置（路径、特征列索引、模型参数、训练超参）
├── requirements.txt           # Python 依赖清单
├── README.md                  # 本文件
├── CLAUDE.md                  # Claude Code AI 助手指令
├── summary.md                 # 数据分析报告（字段说明、GNSS 丢失段分布等）
│
├── dataset/
│   └── 260316_Data/
│       └── 260316_Data.csv    # 原始数据（33MB，7 万行，55 列，10Hz）
│
├── data/
│   ├── __init__.py
│   ├── preprocess.py          # 数据预处理：滑动窗口构造、坐标转换、样本保存
│   ├── train.npz              # [生成] 训练/验证样本
│   └── eval_segments.npz      # [生成] GNSS 丢失评估段
│
├── model/
│   ├── __init__.py
│   ├── imu_cnn.py             # 1D CNN 模型定义（MesNet + DRCorrectionNet）
│   ├── ineuf.py               # 车辆 EKF（预测 + GNSS 更新 + 自适应噪声）
│   ├── best_model.pt          # [生成] 训练好的模型权重
│   └── training_history.npz   # [生成] 训练 loss 历史
│
├── train/
│   ├── __init__.py
│   └── train_model.py         # 训练入口（数据加载、训练循环、早停、保存）
│
├── eval/
│   ├── __init__.py
│   └── eval_model.py          # 评估入口（对比 baseline EKF vs CNN+EKF 轨迹误差）
│
└── export/
    ├── __init__.py
    ├── export_onnx.py          # ONNX 模型导出（用于嵌入式部署）
    └── imu_dr_model.onnx       # [生成] 导出的 ONNX 模型（~16KB）
```

## 数据概览

| 项目 | 说明 |
|------|------|
| 采集地点 | 重庆附近（~29.99°N, ~107.90°E） |
| 时长 | ~701 秒（约 11.7 分钟），10Hz 采样 |
| GNSS 丢失段 | 3 段：60.5s、14.8s、345.8s（长隧道，核心评估段） |
| 输入特征（8 维） | AccX, AccY, AccZ, GyroX, GyroY, GyroZ, HeadingRaw, VehSpdRaw |
| 训练目标（3 维） | avg_yaw_rate, avg_speed, gyro_z_mean（从 GNSS+ 段的位置差分计算） |

## 模型架构

```
输入: (batch, 20, 8)  ── 过去 20 帧的 8 通道 IMU 窗口
    │
    ├─ Conv1d(8 → 32, k=5) → ReLU
    ├─ Conv1d(32 → 32, k=5, dilation=3) → ReLU → Dropout(0.1)
    ├─ AdaptiveAvgPool1d → Linear(32 → 6) → Tanh
    │
输出: (batch, 6)  ── 修正向量 [yaw_rate, speed, gyroZ_bias, accX_bias, accY_bias, heading]
```

- **参数量**：~6,674，极轻量，适合嵌入式部署
- **EKF 状态**：`[east, north, v_east, v_north, yaw]`（5 维，局部 ENU 坐标系）

## 环境配置

```bash
# 创建 conda 环境
conda create -n imu-dr python=3.10 -y
conda activate imu-dr

# 安装依赖
pip install torch numpy pandas scikit-learn onnx matplotlib onnxscript
```

## 训练方式

### 1. 数据预处理

```bash
python data/preprocess.py
```

工作流程：
1. 加载原始 CSV（55 列，BOM 自动处理）
2. 识别 GNSS+ / GNSS- 时间段（通过 UsedSVRaw 列判断）
3. 在 GNSS+ 段上构造滑动窗口样本（窗口=20 帧, 步长=5）
4. 从 GNSS 位置差分计算速度/航向作为训练真值
5. 划分训练集（前 70%）和验证集（后 30%）
6. 保存为 `data/train.npz` 和 `data/eval_segments.npz`

输出：
```
Training samples: 3910
Validation samples: 1677
Found 3 GNSS-loss segments (60.5s, 14.8s, 345.8s)
```

### 2. 模型训练

```bash
python train/train_model.py
```

关键配置（在 `config.py` 中）：

| 参数 | 值 | 说明 |
|------|----|------|
| BATCH_SIZE | 64 | 批次大小 |
| LEARNING_RATE | 1e-3 | 初始学习率 |
| EPOCHS | 50 | 最大训练轮数 |
| EARLY_STOP_PATIENCE | 10 | 验证 loss 连续不降则早停 |
| 优化器 | Adam | 自适应学习率 |
| 学习率调度 | ReduceLROnPlateau | val loss 连续 5 轮不降则减半 |
| 损失函数 | MSE | 均方误差 |
| 梯度裁剪 | max_norm=1.0 | 防止梯度爆炸 |

训练过程会：
- 自动检测 GPU（CUDA），无 GPU 则回退 CPU
- 每个 epoch 打印 train/val loss
- val loss 创新低时保存 `model/best_model.pt`
- 保存训练曲线到 `model/training_history.npz`

### 3. 模型评估

```bash
python eval/eval_model.py
```

评估流程：
1. 加载训练好的模型和原始数据
2. 对每个 GNSS 丢失段，分别运行两种方案：
   - **Baseline EKF**：固定过程噪声，纯 EKF 积分
   - **CNN+EKF**：CNN 动态估计过程噪声，EKF 积分
3. 对比两种方案的轨迹精度，输出指标：
   - `mean_position_error`：平均位置误差（米）
   - `max_position_error`：最大位置误差（米）
4. 生成轨迹对比图 → `eval/evaluation_plots.png`

## 导出方式（嵌入式部署）

```bash
python export/export_onnx.py
```

导出步骤：
1. 加载 PyTorch 模型权重
2. 构造 dummy input `(1, 20, 8)`
3. 通过 `torch.onnx.export` 导出为 ONNX 格式
4. 使用 ONNX checker 验证模型完整性
5. 输出 `export/imu_dr_model.onnx`（约 16KB）

模型信息：
- 输入名：`imu_window`，形状 `(batch_size, 20, 8)`
- 输出名：`corrections`，形状 `(batch_size, 6)`
- 支持动态 batch size
- ONNX opset 版本：自动（PyTorch 2.x 默认为较新版本）

## 关键参数速查

| 参数 | 值 | 位置 |
|------|----|------|
| 窗口大小 | 20 帧 (~2s) | config.py: WINDOW_SIZE |
| 滑动步长 | 5 帧 | config.py: STRIDE |
| VehSpdRaw 标定 | ×0.000769 → m/s | ineuf.py: run_ekf_on_segment |
| 参考坐标 | 29.9894°N, 107.9008°E | config.py: REF_LAT/REF_LON |
| CNN 参数量 | 6,674 | imu_cnn.py |
| 模型大小 (ONNX) | ~16KB | export/imu_dr_model.onnx |

## 依赖

```
torch >= 2.0
numpy >= 1.24
pandas >= 2.0
scikit-learn >= 1.2
onnx >= 1.14
matplotlib >= 3.7
onnxscript  # PyTorch 2.x ONNX 导出所需
```
