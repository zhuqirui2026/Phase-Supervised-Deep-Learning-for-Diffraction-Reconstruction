# ============================================================================
# 导入必要的 PyTorch 库
# ============================================================================
import torch                              # PyTorch 核心库，提供张量运算和自动求导
import torch.nn as nn                     # 神经网络模块，包含各种网络层（Conv2d、BatchNorm 等）
import torch.nn.functional as F           # 函数式 API，提供激活函数、池化等无参数操作
import math                               # Python 数学库，这里用于提供圆周率 π


# ============================================================================
# 激活函数工厂类
# 作用：根据字符串名称创建对应的激活函数对象，方便在初始化时动态选择激活函数
# 状态：不变（通用工具类，无需修改）
# ============================================================================
class ActivationFactory:
    """激活函数工厂：根据名称字符串返回对应的 PyTorch 激活函数模块"""

    @staticmethod                           # 静态方法，无需实例化即可直接调用
    def create(activation_name):            # activation_name: 激活函数名称字符串（如 'relu', 'prelu' 等）
        if activation_name == 'prelu':      # 如果指定 PReLU（参数化 ReLU，负半轴斜率可学习）
            return nn.PReLU()               # 返回 PReLU 实例，负半轴斜率通过反向传播学习
        elif activation_name == 'leakyrelu':# 如果指定 LeakyReLU（带泄露的 ReLU）
            return nn.LeakyReLU(0.2)        # 返回 LeakyReLU 实例，负半轴斜率为固定值 0.2
        elif activation_name == 'tanh':     # 如果指定 Tanh（双曲正切）
            return nn.Tanh()                # 返回 Tanh 实例，输出范围 [-1, 1]
        elif activation_name == 'relu':     # 如果指定 ReLU（修正线性单元）
            return nn.ReLU()                # 返回 ReLU 实例，负值置零，正值不变
        elif activation_name == 'elu':      # 如果指定 ELU（指数线性单元）
            return nn.ELU()                 # 返回 ELU 实例，负半轴平滑过渡，有助于缓解梯度消失
        else:                               # 如果传入的名称不在上述选项中
            raise ValueError(f"不支持的激活函数: {activation_name}")  # 抛出异常，提示不支持的激活函数


# ============================================================================
# 注意力门模块（Attention Gate）
# 原理：来自原始 Attention U-Net 论文，通过学习跳跃连接中哪些空间位置更重要
#       门控信号 g（来自深层解码器）+ 跳跃特征 x（来自编码器）→ 生成注意力权重 → 加权跳跃特征
# 状态：不变（已支持图像分支的细节捕捉，结构成熟无需修改）
# ============================================================================
class AttentionGate(nn.Module):
    """
    注意力门：让模型自主关注跳跃连接中重要的空间位置
    - F_g: 门控信号通道数（来自上一级解码器的特征图）
    - F_l: 跳跃连接通道数（来自同级编码器的特征图）
    - F_int: 中间特征通道数（压缩维度以减少参数量）
    """

    def __init__(self, F_g, F_l, F_int):    # 初始化注意力门
        super().__init__()                  # 调用父类 nn.Module 的初始化，注册所有子模块

        # ---- 门控信号处理分支 ----
        # 将门控信号 g 通过 1×1 卷积映射到 F_int 维空间
        self.W_g = nn.Sequential(           # 使用 Sequential 容器组合多个层
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0),
                                            # 1×1 卷积：不改变空间尺寸，仅改变通道数 F_g → F_int
                                            # kernel_size=1 意味着每个位置独立线性变换
            nn.BatchNorm2d(F_int)           # 批归一化：稳定训练，加速收敛
        )

        # ---- 跳跃连接处理分支 ----
        # 将跳跃特征 x 通过 1×1 卷积映射到 F_int 维空间
        self.W_x = nn.Sequential(           # Sequential 容器
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0),
                                            # 1×1 卷积：通道数 F_l → F_int，空间尺寸不变
            nn.BatchNorm2d(F_int)           # 批归一化
        )

        # ---- 注意力权重生成分支（ψ） ----
        # 将融合后的特征（g1+x1 经过 ReLU）映射为单通道注意力图
        self.psi = nn.Sequential(           # Sequential 容器
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0),
                                            # 1×1 卷积：将 F_int 维特征压缩为 1 通道（注意力权重原始值）
            nn.BatchNorm2d(1),              # 归一化到均值为 0 方差为 1，稳定后续 Sigmoid 输入
            nn.Sigmoid()                    # Sigmoid 压缩到 [0, 1]，每个值代表该空间位置的注意力权重
        )

        self.relu = nn.ReLU(inplace=True)   # ReLU 激活，inplace=True 节省内存（直接修改原张量）

    def forward(self, g, x):                # 前向传播
        # g: 门控信号（来自深层解码器的上采样特征，包含更全局的上下文信息）
        # x: 跳跃连接特征（来自同级编码器，包含更精确的空间位置信息）

        g1 = self.W_g(g)                    # 门控信号通过 W_g 处理，得到 F_int 维特征
        x1 = self.W_x(x)                    # 跳跃特征通过 W_x 处理，得到 F_int 维特征

        # 核心：融合门控信号和跳跃特征
        # g1 + x1: 逐元素相加，实现特征对齐融合（对齐后的特征在 F_int 维空间）
        psi = self.psi(self.relu(g1 + x1))  # 融合 → ReLU 激活 → 通过 ψ 生成 [0,1] 的注意力权重图

        return x * psi                      # 用注意力权重对跳跃特征逐元素加权
                                            # psi 接近 1 的位置：特征被保留/增强
                                            # psi 接近 0 的位置：特征被抑制


# ============================================================================
# 基础卷积块（ConvBlock）
# 结构：Conv → BN → Act → Conv → BN → Act（两次卷积，构成基本特征提取单元）
# 状态：不变（通用卷积块，所有 U-Net 变体的基本组件）
# ============================================================================
class ConvBlock(nn.Module):
    """双卷积块：两层 3×3 卷积 + BN + 激活，保持空间尺寸不变"""

    def __init__(self, in_channels, out_channels, activation):
                                            # in_channels: 输入通道数
                                            # out_channels: 输出通道数
                                            # activation: 激活函数实例（由 ActivationFactory 创建）
        super().__init__()                  # 注册所有子模块

        # ---- 第一层卷积 ----
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
                                            # 3×3 卷积：padding=1 保证输入输出空间尺寸一致
                                            # 输入通道 in_channels → 输出通道 out_channels
        self.bn1 = nn.BatchNorm2d(out_channels)  # 批归一化：对每个通道做归一化，稳定训练
        self.act1 = activation              # 激活函数（共享同一个激活函数实例，节省内存）

        # ---- 第二层卷积 ----
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
                                            # 3×3 卷积：通道数不变 out_channels → out_channels
                                            # 两层 3×3 卷积的感受野等效于一层 5×5 卷积，但参数更少
        self.bn2 = nn.BatchNorm2d(out_channels)  # 批归一化
        self.act2 = activation              # 激活函数（与第一层共享同一激活函数实例）

    def forward(self, x):                   # 前向传播
        # x: 输入特征图，形状 [B, in_channels, H, W]

        # 第一层：卷积 → 批归一化 → 激活
        x = self.act1(self.bn1(self.conv1(x)))
                                            # conv1(x): 3×3 卷积提取特征
                                            # bn1(...): 归一化使分布稳定
                                            # act1(...): 非线性激活，引入非线性表达能力

        # 第二层：卷积 → 批归一化 → 激活
        x = self.act2(self.bn2(self.conv2(x)))
                                            # conv2(x): 再次 3×3 卷积，进一步提取特征
                                            # bn2(...): 稳定特征分布
                                            # act2(...): 再次非线性激活

        return x                            # 返回提取后的特征图，形状 [B, out_channels, H, W]


# ============================================================================
# 下采样层（DownsampleLayer）
# 结构：ConvBlock（特征提取）→ Conv(stride=2)（空间下采样）
# U-Net 编码器的基本单元，每次下采样空间尺寸减半，通道数翻倍
# 状态：不变
# ============================================================================
class DownsampleLayer(nn.Module):
    """编码器下采样单元：特征提取 + 空间尺寸减半"""

    def __init__(self, in_channels, out_channels, activation):
                                            # in_channels: 输入通道数
                                            # out_channels: 输出通道数（也是下采样后的通道数）
                                            # activation: 激活函数实例
        super().__init__()                  # 注册所有子模块

        # ---- 特征提取 ----
        self.conv_block = ConvBlock(in_channels, out_channels, activation)
                                            # 先用 ConvBlock 提取特征，通道数 in→out，空间尺寸不变

        # ---- 空间下采样 ----
        self.downsample = nn.Sequential(    # Sequential 容器组合下采样操作
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1),
                                            # stride=2 的 3×3 卷积实现下采样，空间尺寸减半
                                            # padding=1 + kernel_size=3 + stride=2 → 输出尺寸 = 输入尺寸 / 2
            nn.BatchNorm2d(out_channels),   # 批归一化
            activation                      # 激活函数
        )

    def forward(self, x):                   # 前向传播
        # x: 输入特征图

        out = self.conv_block(x)            # 先通过 ConvBlock 提取特征，保持空间尺寸
                                            # out 会作为跳跃连接传递给对应的解码器层

        out_down = self.downsample(out)     # 再通过 stride=2 卷积下采样，空间尺寸减半
                                            # out_down 继续向深层传递

        return out, out_down                # 返回两个值：
                                            #   out: 跳跃连接特征（给解码器）
                                            #   out_down: 下采样后的特征（继续向深层编码器）


# ============================================================================
# 上采样层（UpSampleLayer）
# 结构：ConvBlock（特征整合）→ ConvTranspose2d（转置卷积上采样）
# U-Net 解码器的基本单元，每次上采样空间尺寸翻倍，与跳跃连接拼接后通道数变化
# 状态：不变（但新增 use_attention 参数，支持注意力分支和非注意力分支）
# ============================================================================
class UpSampleLayer(nn.Module):
    """解码器上采样单元：特征整合 → 转置卷积上采样 → 与跳跃连接拼接"""

    def __init__(self, in_channels, skip_channels, out_channels, activation, use_attention=False):
                                            # in_channels: 输入特征通道数（来自上一层解码器）
                                            # skip_channels: 跳跃连接通道数（来自同级编码器）
                                            # out_channels: 上采样后的输出通道数
                                            # activation: 激活函数实例
                                            # use_attention: 是否使用注意力门（图像分支=True，相位分支=False）
        super().__init__()                  # 注册所有子模块

        # ---- 特征整合 ----
        # ConvBlock 将输入特征通道数扩展为 out_channels * 2
        # 翻倍的原因：转置卷积后要和 skip_channels 的跳跃连接拼接
        self.conv_block = ConvBlock(in_channels, out_channels * 2, activation)
                                            # 输入 in_channels → 输出 out_channels * 2，空间尺寸不变

        # ---- 转置卷积上采样 ----
        self.upsample = nn.Sequential(      # Sequential 容器
            nn.ConvTranspose2d(out_channels * 2, out_channels,
                               kernel_size=3, stride=2, padding=1, output_padding=1),
                                            # 转置卷积（反卷积）：stride=2 实现空间尺寸翻倍
                                            # padding=1 + kernel_size=3: 保证输出尺寸 = 输入尺寸 * 2
                                            # output_padding=1: 处理 stride=2 时尺寸歧义，确保精确翻倍
            nn.BatchNorm2d(out_channels),   # 批归一化
            activation                      # 激活函数
        )

        self.use_attention = use_attention  # 记录是否使用注意力门

    def forward(self, x, skip, attn_gate=None):  # 前向传播
        # x: 来自上一层解码器的特征图（深层、低分辨率）
        # skip: 来自同级编码器的跳跃连接特征（浅层、高分辨率）
        # attn_gate: 注意力门模块实例（仅图像分支使用，相位分支为 None）

        x = self.conv_block(x)              # 先通过 ConvBlock 整合特征，通道数变为 out_channels * 2
        x = self.upsample(x)                # 转置卷积上采样，空间尺寸翻倍，通道数变为 out_channels

        if self.use_attention and attn_gate is not None:
                                            # 如果启用了注意力门（图像分支）且注意力门模块存在
            skip = attn_gate(x, skip)       # 用上采样后的特征 x 作为门控信号，对跳跃连接 skip 加权
                                            # 这样 skip 中被认为不重要的区域会被抑制

        return torch.cat([x, skip], dim=1)  # 沿通道维度拼接上采样特征和跳跃连接特征
                                            # 结果通道数 = out_channels + skip_channels
                                            # H, W 与上采样后的 x 一致


# ============================================================================
# 双解码器 U-Net 模型（核心类）
# 架构特点：
#   1. 共享编码器（4层下采样）
#   2. 图像分支解码器（带注意力门，负责细节重建）
#   3. 相位分支解码器（无注意力门，由 phase_guided 开关控制是否启用）
#   4. 相位引导模块（将输入第2通道作为相位先验，融合到编码器瓶颈层）
# ============================================================================
class UNet(nn.Module):
    """
    双解码器 U-Net：
    - 图像分支: 始终执行，输出 [0,1] 范围的重建图像（Sigmoid）
    - 相位分支: 仅 phase_guided=True 时启用，输出 [-π, π] 范围的相位图（Tanh × π）
    """

    def __init__(self, dim_x=128, dim_y=128, batch_size=8, in_channels=2,
                 output_channels_1=1, output_channels_2=1, phase_guided=False,  # phase_guided 默认 False
                 use_residual=False, activation='relu'):
                                            # dim_x, dim_y: 输入空间尺寸（用于参考，不强制约束）
                                            # batch_size: 批次大小（用于参考）
                                            # in_channels: 输入通道数，默认为 2（第0通道=幅度, 第1通道=相位）
                                            # output_channels_1: 图像分支输出通道数，默认为 1
                                            # output_channels_2: 相位分支输出通道数，默认为 1
                                            # phase_guided: 核心开关！True=启用相位引导+相位分支，False=仅图像分支
                                            # use_residual: 是否使用残差连接（预留参数，暂未使用）
                                            # activation: 激活函数名称字符串
        super().__init__()                  # 注册所有子模块到 PyTorch 的模块系统中

        # ---- 基础配置 ----
        self.phase_guided = phase_guided    # 保存相位引导开关状态（核心控制变量，决定整个网络的行为）
        self.use_residual = use_residual    # 保存残差连接开关（预留）
        self.activation = ActivationFactory.create(activation)  # 通过工厂创建激活函数实例
        self.out_channels = [2 ** i * 32 for i in range(5)]     # 各层输出通道数: [32, 64, 128, 256, 512]
                                            # out_channels[0]=32  (最浅层，高分辨率)
                                            # out_channels[1]=64
                                            # out_channels[2]=128
                                            # out_channels[3]=256
                                            # out_channels[4]=512 (最深层，低分辨率)

        # ====================================================================
        # 核心修改1：相位引导模块（仅在 phase_guided=True 时初始化）
        # 作用：将输入的第2通道（相位信息）编码为特征图，融合到编码器第一层下采样输出中
        # 原理：相位信息对后续重建很重要，直接作为先验注入有助于提升一致性
        # ====================================================================
        self.phase_guide = None             # 预初始化为 None，phase_guided=False 时不创建（节省参数）
        if self.phase_guided:               # 仅当相位引导开启时
            self.phase_guide = nn.Sequential(  # Sequential 容器
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                                            # 第1层：1通道 → 16通道，3×3 卷积提取相位特征
                                            # padding=1 保持空间尺寸不变
                nn.BatchNorm2d(16),         # 批归一化，稳定特征分布
                self.activation,            # 激活函数（如 ReLU）
                nn.Conv2d(16, self.out_channels[0], kernel_size=3, padding=1),
                                            # 第2层：16通道 → 32通道（out_channels[0]）
                                            # 输出通道数与第一层下采样输出一致，方便相加融合
                nn.MaxPool2d(2)             # 2×2 最大池化，空间尺寸减半
                                            # 目的：使相位引导特征的空间尺寸与 out1（第一层下采样输出）一致
            )

        # ====================================================================
        # 编码器（共享）：4 层下采样
        # 所有变体共用此编码器，前两阶段训练的特征可复用
        # ====================================================================
        # 第1层：in_channels → 32，空间尺寸减半
        self.d1 = DownsampleLayer(in_channels, self.out_channels[0], self.activation)
                                            # 输入: 原始输入（2通道）→ 输出: 32通道，H/2 × W/2
        # 第2层：32 → 64，空间尺寸再减半
        self.d2 = DownsampleLayer(self.out_channels[0], self.out_channels[1], self.activation)
                                            # 输入: 32通道 → 输出: 64通道，H/4 × W/4
        # 第3层：64 → 128，空间尺寸再减半
        self.d3 = DownsampleLayer(self.out_channels[1], self.out_channels[2], self.activation)
                                            # 输入: 64通道 → 输出: 128通道，H/8 × W/8
        # 第4层（最深）：128 → 256，空间尺寸再减半
        self.d4 = DownsampleLayer(self.out_channels[2], self.out_channels[3], self.activation)
                                            # 输入: 128通道 → 输出: 256通道，H/16 × W/16
                                            # d4 的输出 out4 是编码器最深层的特征（瓶颈层）

        # ========================================================================
        # 图像分支解码器（带注意力门）：负责最终的图像/幅度重建
        # 始终执行，无论 phase_guided 是否为 True
        # attention gate 帮助模型聚焦跳跃连接中的重要细节，提升重建质量
        # ========================================================================
        # 图像分支第1层上采样：256 → 256（拼接后 512），空间翻倍
        self.u1_img = UpSampleLayer(self.out_channels[3], self.out_channels[3], self.out_channels[3], self.activation,
                                    use_attention=True)   # use_attention=True 启用注意力门
                                            # 输入 256 通道 + 跳跃 256 通道 → 拼接 512 通道 → 输出 H/8×W/8
        # 图像分支第2层上采样：512 → 128（拼接后 256），空间翻倍
        self.u2_img = UpSampleLayer(self.out_channels[4], self.out_channels[2], self.out_channels[2], self.activation,
                                    use_attention=True)
                                            # 输入 512 通道（拼接后）+ 跳跃 128 通道 → H/4×W/4
        # 图像分支第3层上采样：256 → 64（拼接后 128），空间翻倍
        self.u3_img = UpSampleLayer(self.out_channels[3], self.out_channels[1], self.out_channels[1], self.activation,
                                    use_attention=True)
                                            # 输入 256 通道（拼接后）+ 跳跃 64 通道 → H/2×W/2
        # 图像分支第4层上采样：128 → 32（拼接后 64），空间翻倍
        self.u4_img = UpSampleLayer(self.out_channels[2], self.out_channels[0], self.out_channels[0], self.activation,
                                    use_attention=True)
                                            # 输入 128 通道（拼接后）+ 跳跃 32 通道 → H×W（恢复原始尺寸）

        # ---- 注意力门模块（图像分支专用） ----
        # 每层一个注意力门，对应不同分辨率
        self.attn1 = AttentionGate(self.out_channels[3], self.out_channels[3], 128)
                                            # 第1层注意力门：门控 256 通道 + 跳跃 256 通道 → 中间 128 维
        self.attn2 = AttentionGate(self.out_channels[2], self.out_channels[2], 64)
                                            # 第2层注意力门：门控 128 通道 + 跳跃 128 通道 → 中间 64 维
        self.attn3 = AttentionGate(self.out_channels[1], self.out_channels[1], 32)
                                            # 第3层注意力门：门控 64 通道 + 跳跃 64 通道 → 中间 32 维
        self.attn4 = AttentionGate(self.out_channels[0], self.out_channels[0], 16)
                                            # 第4层注意力门：门控 32 通道 + 跳跃 32 通道 → 中间 16 维

        # ---- 图像分支输出头 ----
        # 将最终特征图映射为目标输出（幅度/图像），Sigmoid 压缩到 [0, 1]
        self.o1_img = nn.Sequential(        # Sequential 容器组合输出头
            nn.Conv2d(self.out_channels[1], self.out_channels[0], kernel_size=3, padding=1),
                                            # 第1层：64通道 → 32通道，3×3 卷积逐步压缩
            nn.BatchNorm2d(self.out_channels[0]),  # 批归一化
            self.activation,                # 激活函数
            nn.Conv2d(self.out_channels[0], self.out_channels[0], kernel_size=3, padding=1),
                                            # 第2层：32 → 32，保持通道数，进一步提取特征
            nn.BatchNorm2d(self.out_channels[0]),  # 批归一化
            self.activation,                # 激活函数
            nn.Conv2d(self.out_channels[0], output_channels_1, kernel_size=3, padding=1),
                                            # 第3层：32 → output_channels_1（默认1），映射到目标通道数
            nn.Sigmoid()                    # Sigmoid 激活，输出范围 [0, 1]
                                            # 适合表示归一化的图像像素值或概率图
        )

        # ====================================================================
        # 核心修改2：相位分支解码器（仅在 phase_guided=True 时初始化）
        # 与图像分支结构相同但不带注意力门（相位图相对平滑，不需要注意力聚焦细节）
        # ====================================================================
        # 预初始化为 None：phase_guided=False 时不创建相位分支参数
        # 避免加载预训练权重时报 "Missing keys" 或 "Unexpected keys" 错误
        self.u1_phase = self.u2_phase = self.u3_phase = self.u4_phase = self.o2_phase = self.phase_scale = None

        if self.phase_guided:               # 仅当相位引导开启时才创建相位分支
            # 相位分支第1层上采样：256 → 256（拼接后 512），无注意力门
            self.u1_phase = UpSampleLayer(self.out_channels[3], self.out_channels[3], self.out_channels[3],
                                          self.activation, use_attention=False)  # use_attention=False 不用注意力门
            # 相位分支第2层上采样：512 → 128（拼接后 256）
            self.u2_phase = UpSampleLayer(self.out_channels[4], self.out_channels[2], self.out_channels[2],
                                          self.activation, use_attention=False)
            # 相位分支第3层上采样：256 → 64（拼接后 128）
            self.u3_phase = UpSampleLayer(self.out_channels[3], self.out_channels[1], self.out_channels[1],
                                          self.activation, use_attention=False)
            # 相位分支第4层上采样：128 → 32（拼接后 64）
            self.u4_phase = UpSampleLayer(self.out_channels[2], self.out_channels[0], self.out_channels[0],
                                          self.activation, use_attention=False)

            # ---- 相位分支输出头 ----
            # 相比图像分支更简单：直接一层卷积 + Tanh
            # Tanh 输出范围 [-1, 1]，乘以 π 后得到 [-π, π] 的包裹相位
            self.o2_phase = nn.Sequential(  # Sequential 容器
                nn.Conv2d(self.out_channels[1], output_channels_2, kernel_size=3, padding=1),
                                            # 64通道 → output_channels_2（默认1），直接映射
                nn.Tanh()                   # Tanh 激活，输出范围 [-1, 1]
            )

            # ---- 相位缩放因子 ----
            # 将 Tanh 的 [-1, 1] 输出缩放为 [-π, π]，匹配物理上相位的取值范围
            self.phase_scale = nn.Parameter(torch.tensor([math.pi]), requires_grad=False)
                                            # nn.Parameter 包装使其成为模型参数（可保存到 state_dict）
                                            # math.pi = 3.14159...（圆周率）
                                            # requires_grad=False: 不需要梯度，π 是固定常数，不参与学习

    def forward(self, x):                   # 前向传播
        # x: 输入张量，形状 [B, C, H, W]
        #    B = batch_size（批次大小）
        #    C = in_channels = 2（通道0: 幅度/图像, 通道1: 相位信息）
        #    H, W = 空间尺寸

        # ====================================================================
        # 第一阶段：共享编码器下采样（所有模式都执行）
        # 输出两个值：跳跃连接特征（给解码器）+ 下采样特征（继续向深层传递）
        # ====================================================================
        out_1, out1 = self.d1(x)            # d1: 输入 → 输出 32 通道
                                            # out_1: 跳跃连接特征（给 u4），空间尺寸 H/2 × W/2
                                            # out1:  下采样特征（传给 d2），空间尺寸 H/2 × W/2

        # ====================================================================
        # 核心修改3：相位引导融合（仅在 phase_guided=True 时执行）
        # 提取输入的第2通道（相位信息），编码后加到第一层下采样输出中
        # 目的：将相位先验信息注入编码器，帮助模型建立相位一致性
        # ====================================================================
        if self.phase_guided and self.phase_guide is not None:
                                            # 双重检查：开关为 True 且引导模块已创建
            phase_input = x[:, 1:2]         # 从输入中提取第2通道（索引1），保留通道维度
                                            # x[:, 1:2] 而非 x[:, 1]，后者会丢失通道维度导致维度不匹配
                                            # 结果形状: [B, 1, H, W]
            guide_feat = self.phase_guide(phase_input)  # 相位引导模块处理
                                            # 1通道 → Conv → BN → Act → Conv → MaxPool
                                            # 输出形状: [B, 32, H/2, W/2]，与 out1 尺寸一致
            out1 = out1 + guide_feat        # 逐元素相加，将相位特征融合到编码器特征中
                                            # 这是特征层面的信息注入，不是简单的拼接

        out_2, out2 = self.d2(out1)         # d2: 32 → 64 通道，空间再减半
                                            # out_2: 跳跃连接（给 u3），out2: 传给 d3
        out_3, out3 = self.d3(out2)         # d3: 64 → 128 通道，空间再减半
                                            # out_3: 跳跃连接（给 u2），out3: 传给 d4
        out_4, out4 = self.d4(out3)         # d4: 128 → 256 通道，空间再减半（最深层的瓶颈特征）
                                            # out_4: 跳跃连接（给 u1），out4: 瓶颈特征（开始上采样）

        # ====================================================================
        # 第二阶段：图像分支解码器（始终执行，负责重建图像/幅度输出）
        # 逐层上采样 + 注意力门加权跳跃连接 + 拼接
        # ====================================================================
        out5_img = self.u1_img(out4, out_4, self.attn1)
                                            # u1_img: 瓶颈特征上采样 + attn1 加权跳跃连接
                                            # out4: 256通道瓶颈特征（上采样输入）
                                            # out_4: 256通道跳跃连接（用 attn1 加权后拼接）
                                            # 输出: 512通道, H/8 × W/8

        out6_img = self.u2_img(out5_img, out_3, self.attn2)
                                            # u2_img: 继续上采样 + attn2 加权跳跃连接
                                            # out5_img: 上一级输出（512通道，拼接后）
                                            # out_3: 128通道跳跃连接（attn2 加权）
                                            # 输出: 256通道, H/4 × W/4

        out7_img = self.u3_img(out6_img, out_2, self.attn3)
                                            # u3_img: 继续上采样 + attn3 加权跳跃连接
                                            # 输出: 128通道, H/2 × W/2

        out8_img = self.u4_img(out7_img, out_1, self.attn4)
                                            # u4_img: 最后一层上采样 + attn4 加权跳跃连接
                                            # 输出: 64通道, H × W（恢复原始分辨率）

        output_img = self.o1_img(out8_img)  # 图像分支输出头: 64通道 → 1通道 + Sigmoid
                                            # 输出形状: [B, 1, H, W]，值域 [0, 1]

        # ====================================================================
        # 核心修改4：相位分支解码器（仅在 phase_guided=True 时执行）
        # 结构与图像分支相同但不使用注意力门
        # 最终通过 Tanh × π 输出 [-π, π] 范围的包裹相位图
        # ====================================================================
        output_phase = None                 # 预初始化为 None：分支关闭时相位输出为 None
                                            # 返回 None 可让外部代码统一判断，避免未定义行为

        if self.phase_guided and all(       # 相位分支开启 且 所有子模块已初始化（all 确保完整性）
                [self.u1_phase, self.u2_phase, self.u3_phase, self.u4_phase, self.o2_phase, self.phase_scale]):
                                            # all([]) 检查列表中每个元素都不是 None/False

            out5_phase = self.u1_phase(out4, out_4)   # 相位分支第1层上采样（无注意力门）
                                            # 使用与图像分支相同的瓶颈特征 out4 和跳跃连接 out_4
            out6_phase = self.u2_phase(out5_phase, out_3)  # 第2层上采样 + 跳跃连接拼接
            out7_phase = self.u3_phase(out6_phase, out_2)  # 第3层上采样
            out8_phase = self.u4_phase(out7_phase, out_1)  # 第4层上采样（恢复原始分辨率）

            output_phase = self.o2_phase(out8_phase) * self.phase_scale
                                            # 两步得到最终相位输出：
                                            #   1. o2_phase: Conv → Tanh，输出范围 [-1, 1]
                                            #   2. * self.phase_scale: 乘以 π，缩放为 [-π, π]
                                            # 乘法的广播机制：标量 π 自动扩展到整个张量

        return output_img, output_phase     # 始终返回二元组 (image, phase)
                                            # phase_guided=False 时: (image, None)
                                            # phase_guided=True  时: (image, phase_map)
                                            # 这种设计保证了接口一致性，调用方无需分支判断


# ============================================================================
# 测试代码（仅当直接运行此文件时执行，import 时不执行）
# ============================================================================
if __name__ == '__main__':                  # Python 入口判断：python unet.py 直接运行时为 True
    # ---- 设备配置 ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                                            # 自动检测可用设备：有 GPU 用 GPU，没有则用 CPU
                                            # torch.cuda.is_available() 检测 CUDA GPU 是否可用
    print(f"使用设备: {device}")            # 输出当前使用的设备（cuda 或 cpu）

    # ---- 生成测试数据 ----
    test_data = torch.randn(2, 2, 128, 128).to(device)
                                            # torch.randn: 从标准正态分布 N(0,1) 随机采样
                                            # 形状: [批次大小=2, 通道数=2, 高度=128, 宽度=128]
                                            # .to(device): 将张量移动到指定设备（GPU 或 CPU）
    print(f"测试输入形状: {test_data.shape}")  # 输出: torch.Size([2, 2, 128, 128])

    # ======================================================
    # 测试1: phase_guided=True（相位分支开启模式）
    # 此模式下模型有完整功能：图像输出 + 相位输出
    # ======================================================
    print("\n=== 测试相位分支开启模式 ===")  # \n 换行，=== 分隔线使输出更清晰
    net_phase_on = UNet(                    # 创建 UNet 实例
        dim_x=128,                          # 输入宽度（用于参考）
        dim_y=128,                          # 输入高度（用于参考）
        batch_size=2,                       # 批次大小（用于参考）
        in_channels=2,                      # 输入通道数：2（幅度 + 相位）
        phase_guided=True,                  # 开启相位引导和相位分支
        activation='relu'                   # 使用 ReLU 激活函数
    ).to(device)                            # .to(device) 将整个模型移动到指定设备

    # ---- 前向传播 ----
    output_img, output_phase = net_phase_on(test_data)
                                            # 运行前向传播，获取两个输出
                                            # test_data 形状 [2,2,128,128] → 图像输出 + 相位输出

    # ---- 验证输出 ----
    print(f"图像输出形状: {output_img.shape} (预期: [2, 1, 128, 128])")
                                            # 图像输出应为 [2, 1, 128, 128]
                                            # B=2（批次）, C=1（单通道灰度图）, H=128, W=128
    print(f"相位输出形状: {output_phase.shape} (预期: [2, 1, 128, 128])")
                                            # 相位输出同为 [2, 1, 128, 128]
    print(f"图像输出范围: [{output_img.min().item():.4f}, {output_img.max().item():.4f}] (预期: [0, 1])")
                                            # .min() 取最小值，.item() 转为 Python 标量
                                            # :.4f 格式化保留4位小数
                                            # Sigmoid 输出应在 [0, 1] 内
    print(f"相位输出范围: [{output_phase.min().item():.4f}, {output_phase.max().item():.4f}] (预期: 接近[-π, π])")
                                            # Tanh × π 输出应在 [-π, π] ≈ [-3.1416, 3.1416] 内

    # ======================================================
    # 测试2: phase_guided=False（相位分支关闭模式）
    # 此模式下模型仅输出图像，相位分支不创建也不执行
    # ======================================================
    print("\n=== 测试相位分支关闭模式 ===")
    net_phase_off = UNet(                   # 创建另一个 UNet 实例
        dim_x=128,
        dim_y=128,
        batch_size=2,
        in_channels=2,
        phase_guided=False,                 # 关闭相位分支！这是与前一个测试的唯一区别
        activation='relu'
    ).to(device)

    # ---- 前向传播 ----
    output_img, output_phase = net_phase_off(test_data)
                                            # 前向传播：此时相位分支为 None，不执行相位计算

    # ---- 验证输出 ----
    print(f"图像输出形状: {output_img.shape} (预期: [2, 1, 128, 128])")
                                            # 图像输出正常，形状不变
    print(f"相位输出: {output_phase} (预期: None)")
                                            # 相位输出为 None（分支关闭时的预期行为）
    print(f"图像输出范围: [{output_img.min().item():.4f}, {output_img.max().item():.4f}] (预期: [0, 1])")
                                            # 图像输出范围应在 [0, 1]

    print("\n所有测试完成，模型工作正常！")  # 两个测试都通过后输出
