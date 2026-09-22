import os
import sys
import time
import re
import math
from collections.abc import Iterable

import cv2
import hiddenlayer as hl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
# from numpy.core.numeric import ones_like  # Deprecated in NumPy 2.x
from numpy import ones_like
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch import nn
from torch.autograd import Variable
# 导入学习率调度器
from torch.optim.lr_scheduler import ReduceLROnPlateau

import torchvision.transforms.functional
from loss import PSNR, SSIM
from model.model import realFFT, realiFFT  # 保留原模型路径

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

sys.path.append('..')


# 保留原UNet结构与参数初始化优化
class ActivationFactory:
    @staticmethod
    def create(activation_name):
        if activation_name == 'prelu':
            return nn.PReLU()
        elif activation_name == 'leakyrelu':
            return nn.LeakyReLU(0.2)
        elif activation_name == 'tanh':
            return nn.Tanh()
        elif activation_name == 'relu':
            return nn.ReLU()
        elif activation_name == 'elu':
            return nn.ELU()
        else:
            raise ValueError(f"不支持的激活函数: {activation_name}")


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.psi(self.relu(g1 + x1))
        return x * psi


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, activation):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = activation
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = activation
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.act1(self.bn1(self.conv1(x)))
        x = self.act2(self.bn2(self.conv2(x)))
        return x


class DownsampleLayer(nn.Module):
    def __init__(self, in_channels, out_channels, activation):
        super().__init__()
        self.conv_block = ConvBlock(in_channels, out_channels, activation)
        self.downsample = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            activation
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.downsample.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        out = self.conv_block(x)
        out_down = self.downsample(out)
        return out, out_down


class UpSampleLayer(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, activation, use_attention=False):
        super().__init__()
        self.conv_block = ConvBlock(in_channels, out_channels * 2, activation)
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(out_channels * 2, out_channels,
                               kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(out_channels),
            activation
        )
        self.use_attention = use_attention
        self._init_weights()

    def _init_weights(self):
        for m in self.upsample.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x, skip, attn_gate=None):
        x = self.conv_block(x)
        x = self.upsample(x)
        if self.use_attention and attn_gate is not None:
            skip = attn_gate(x, skip)
        return torch.cat([x, skip], dim=1)


class UNet(nn.Module):
    def __init__(self, dim_x=128, dim_y=128, batch_size=8, in_channels=2,
                 output_channels_1=1, output_channels_2=1, phase_guided=False,
                 use_residual=False, activation='relu'):
        super().__init__()
        self.phase_guided = phase_guided
        self.use_residual = use_residual
        self.activation = ActivationFactory.create(activation)
        self.out_channels = [2 ** i * 32 for i in range(5)]  # [32,64,128,256,512]

        self.phase_guide = None
        if self.phase_guided:
            self.phase_guide = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                self.activation,
                nn.Conv2d(16, self.out_channels[0], kernel_size=3, padding=1),
                nn.MaxPool2d(2)
            )
            self._init_phase_guide()

        self.d1 = DownsampleLayer(in_channels, self.out_channels[0], self.activation)
        self.d2 = DownsampleLayer(self.out_channels[0], self.out_channels[1], self.activation)
        self.d3 = DownsampleLayer(self.out_channels[1], self.out_channels[2], self.activation)
        self.d4 = DownsampleLayer(self.out_channels[2], self.out_channels[3], self.activation)

        self.u1_img = UpSampleLayer(self.out_channels[3], self.out_channels[3], self.out_channels[3], self.activation,
                                    use_attention=True)
        self.u2_img = UpSampleLayer(self.out_channels[4], self.out_channels[2], self.out_channels[2], self.activation,
                                    use_attention=True)
        self.u3_img = UpSampleLayer(self.out_channels[3], self.out_channels[1], self.out_channels[1], self.activation,
                                    use_attention=True)
        self.u4_img = UpSampleLayer(self.out_channels[2], self.out_channels[0], self.out_channels[0], self.activation,
                                    use_attention=True)
        self.attn1 = AttentionGate(self.out_channels[3], self.out_channels[3], 128)
        self.attn2 = AttentionGate(self.out_channels[2], self.out_channels[2], 64)
        self.attn3 = AttentionGate(self.out_channels[1], self.out_channels[1], 32)
        self.attn4 = AttentionGate(self.out_channels[0], self.out_channels[0], 16)
        self.o1_img = nn.Sequential(
            nn.Conv2d(self.out_channels[1], self.out_channels[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(self.out_channels[0]),
            self.activation,
            nn.Conv2d(self.out_channels[0], self.out_channels[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(self.out_channels[0]),
            self.activation,
            nn.Conv2d(self.out_channels[0], output_channels_1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        self._init_output_layer()

        self.u1_phase = self.u2_phase = self.u3_phase = self.u4_phase = self.o2_phase = self.phase_scale = None
        if self.phase_guided:
            self.u1_phase = UpSampleLayer(self.out_channels[3], self.out_channels[3], self.out_channels[3],
                                          self.activation, use_attention=False)
            self.u2_phase = UpSampleLayer(self.out_channels[4], self.out_channels[2], self.out_channels[2],
                                          self.activation, use_attention=False)
            self.u3_phase = UpSampleLayer(self.out_channels[3], self.out_channels[1], self.out_channels[1],
                                          self.activation, use_attention=False)
            self.u4_phase = UpSampleLayer(self.out_channels[2], self.out_channels[0], self.out_channels[0],
                                          self.activation, use_attention=False)
            self.o2_phase = nn.Sequential(
                nn.Conv2d(self.out_channels[1], output_channels_2, kernel_size=3, padding=1),
                nn.Tanh()
            )
            self.phase_scale = nn.Parameter(torch.tensor([math.pi]), requires_grad=False)
            self._init_phase_output_layer()

    def _init_phase_guide(self):
        for m in self.phase_guide.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def _init_output_layer(self):
        for m in self.o1_img.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('sigmoid'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def _init_phase_output_layer(self):
        for m in self.o2_phase.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('tanh'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        out_1, out1 = self.d1(x)

        if self.phase_guided and self.phase_guide is not None:
            phase_input = x[:, 1:2]
            guide_feat = self.phase_guide(phase_input)
            out1 = out1 + guide_feat

        out_2, out2 = self.d2(out1)
        out_3, out3 = self.d3(out2)
        out_4, out4 = self.d4(out3)

        out4 = torch.clamp(out4, min=-10.0, max=10.0)
        out3 = torch.clamp(out3, min=-10.0, max=10.0)

        out5_img = self.u1_img(out4, out_4, self.attn1)
        out5_img = torch.clamp(out5_img, min=-10.0, max=10.0)
        out6_img = self.u2_img(out5_img, out_3, self.attn2)
        out6_img = torch.clamp(out6_img, min=-10.0, max=10.0)
        out7_img = self.u3_img(out6_img, out_2, self.attn3)
        out7_img = torch.clamp(out7_img, min=-10.0, max=10.0)
        out8_img = self.u4_img(out7_img, out_1, self.attn4)
        out8_img = torch.clamp(out8_img, min=-10.0, max=10.0)
        output_img = self.o1_img(out8_img)

        output_phase = None
        if self.phase_guided and all(
                [self.u1_phase, self.u2_phase, self.u3_phase, self.u4_phase, self.o2_phase, self.phase_scale]):
            out5_phase = self.u1_phase(out4, out_4)
            out5_phase = torch.clamp(out5_phase, min=-10.0, max=10.0)
            out6_phase = self.u2_phase(out5_phase, out_3)
            out6_phase = torch.clamp(out6_phase, min=-10.0, max=10.0)
            out7_phase = self.u3_phase(out6_phase, out_2)
            out7_phase = torch.clamp(out7_phase, min=-10.0, max=10.0)
            out8_phase = self.u4_phase(out7_phase, out_1)
            out8_phase = torch.clamp(out8_phase, min=-10.0, max=10.0)
            output_phase = self.o2_phase(out8_phase) * self.phase_scale

        return output_img, output_phase, out_3, out_4


# -------------------------- 核心修改：BatchNorm半冻结逻辑（已保留，无需改动） --------------------------
def set_freeze_by_names(model, layer_names, freeze=True):
    if not isinstance(layer_names, Iterable):
        layer_names = [layer_names]
    for name, child in model.named_children():
        if name not in layer_names:
            continue

        # 1. 冻结/解冻当前层所有参数（包括BatchNorm的weight/bias）
        for param in child.parameters():
            param.requires_grad = not freeze

        # 2. BatchNorm半冻结：仅冻结weight/bias，允许统计量更新（删除原关闭统计量的逻辑）
        for sub_name, sub_child in child.named_modules():
            if isinstance(sub_child, (nn.BatchNorm2d, nn.BatchNorm1d, nn.BatchNorm3d)):
                if freeze:
                    # 仅冻结可学习参数，不改变层模式（保持train，统计量自动更新）
                    sub_child.weight.requires_grad = False
                    sub_child.bias.requires_grad = False
                else:
                    # 解冻时恢复参数可训练，保持层模式（train）
                    sub_child.weight.requires_grad = True
                    sub_child.bias.requires_grad = True


def freeze_by_names(model, layer_names):
    set_freeze_by_names(model, layer_names, True)


def unfreeze_by_names(model, layer_names):
    set_freeze_by_names(model, layer_names, False)


def set_freeze_by_idxs(model, idxs, freeze=True):
    if not isinstance(idxs, Iterable):
        idxs = [idxs]
    num_child = len(list(model.children()))
    idxs = tuple(map(lambda idx: num_child + idx if idx < 0 else idx, idxs))
    for idx, child in enumerate(model.children()):
        if idx not in idxs:
            continue

        # 1. 冻结/解冻当前层所有参数（包括BatchNorm的weight/bias）
        for param in child.parameters():
            param.requires_grad = not freeze

        # 2. BatchNorm半冻结：仅冻结weight/bias，允许统计量更新（删除原关闭统计量的逻辑）
        for sub_name, sub_child in child.named_modules():
            if isinstance(sub_child, (nn.BatchNorm2d, nn.BatchNorm1d, nn.BatchNorm3d)):
                if freeze:
                    # 仅冻结可学习参数，不改变层模式（保持train，统计量自动更新）
                    sub_child.weight.requires_grad = False
                    sub_child.bias.requires_grad = False
                else:
                    # 解冻时恢复参数可训练，保持层模式（train）
                    sub_child.weight.requires_grad = True
                    sub_child.bias.requires_grad = True


def freeze_by_idxs(model, idxs):
    set_freeze_by_idxs(model, idxs, True)


def unfreeze_by_idxs(model, idxs):
    set_freeze_by_idxs(model, idxs, False)


# -----------------------------------------------------------------------------

# 保留辅助函数与梯度监控
def mkdir(path):
    isExists = os.path.exists(path)
    if not isExists:
        os.makedirs(path)


# -------------------------- 修改：预处理流程改为 300×300 剪裁 → 128×128 压缩 --------------------------
def readimg2net(name, crop_size=300, out_size=128):
    """
    预处理流程（crop300版本）：
    1. 以最亮点为中心平移图像（np.roll）
    2. 从图像中心剪裁为 crop_size×crop_size（默认300×300）
    3. 压缩为 out_size×out_size（默认128×128）
    4. 输出 (1,1,128,128) tensor，直接作为网络输入
    """
    # 1. 读取衍射图
    diffraction_I = cv2.imread(name, -1)
    if diffraction_I is None:
        raise FileNotFoundError(f"未找到衍射图文件：{name}，请检查路径")

    # 2. 预处理：转为float32
    diffraction_I = diffraction_I.astype(np.float32)

    # 3. 找到最大值位置
    (nh, nw) = np.unravel_index(diffraction_I.argmax(), diffraction_I.shape)

    # 4. 以最亮点为中心平移图像（roll到图像中心）
    h_center = diffraction_I.shape[0] // 2
    w_center = diffraction_I.shape[1] // 2
    shift_h = h_center - nh
    shift_w = w_center - nw
    diffraction_I_shifted = np.roll(diffraction_I, shift=(shift_h, shift_w), axis=(0, 1))

    # 5. 从图像中心剪裁为 crop_size × crop_size（默认300×300）
    half = crop_size // 2
    h_start = h_center - half
    h_end = h_center + half
    w_start = w_center - half
    w_end = w_center + half
    diffraction_I_cropped = diffraction_I_shifted[h_start:h_end, w_start:w_end]

    # 补零处理（当原图尺寸不足 crop_size 时）
    if diffraction_I_cropped.shape[0] < crop_size or diffraction_I_cropped.shape[1] < crop_size:
        h_pad = max(0, crop_size - diffraction_I_cropped.shape[0])
        w_pad = max(0, crop_size - diffraction_I_cropped.shape[1])
        diffraction_I_cropped = np.pad(
            diffraction_I_cropped,
            ((h_pad // 2, h_pad - h_pad // 2), (w_pad // 2, w_pad - w_pad // 2)),
            mode='constant'
        )

    # 6. 归一化（消除量级影响）
    max_val = np.max(diffraction_I_cropped)
    if max_val == 0:
        raise ValueError("衍射图强度全为0，无效数据")
    diffraction_I_norm = diffraction_I_cropped / max_val

    # 7. 压缩为 out_size×out_size（默认128×128）
    diffraction_I_resized = cv2.resize(diffraction_I_norm, (out_size, out_size),
                                       interpolation=cv2.INTER_AREA)

    # 转换为tensor格式 (1,1,128,128)
    diffraction_tensor = torch.from_numpy(diffraction_I_resized).unsqueeze(0).unsqueeze(0)
    return diffraction_tensor  # 输出形状：(1,1,128,128)


def readimg2amp(name, dim=(128, 128), out_size=300):
    amp = Image.open(name)
    amp = np.array(amp.convert('L'))
    amp = amp.astype(np.float32)
    amp = amp / np.max(amp)
    # 使用cv2.resize压缩到指定dim（128×128），保持与预处理流程一致
    amp_resized = cv2.resize(amp, dim, interpolation=cv2.INTER_AREA)
    amp_tensor = torch.from_numpy(amp_resized).to(device)
    H = realFFT()
    diffraction_I, _ = H(amp_tensor, torch.ones_like(amp_tensor), out_size)
    diffraction_I = diffraction_I.unsqueeze(0).unsqueeze(0)
    amp_tensor = amp_tensor.unsqueeze(0).unsqueeze(0)
    return diffraction_I, amp_tensor


# -----------------------------------------------------------------------------

def LF_NNPsupport(g1, percent):
    gs, indices = torch.sort(g1.reshape(-1))
    m = g1.size(-2)
    n = g1.size(-1)
    thre = gs[int(np.round(m * n * (1 - percent)))]
    S = (g1 >= thre)
    Num = torch.sum(S != 0).clamp(min=1)
    AVRG = torch.sum(S * g1) / Num
    g2 = g1 - 0.4 * g1 * (g1 > (4 * AVRG))
    return S, g2


def addrun(valid_folder, dp=-2):
    valid_folder = os.path.normpath(valid_folder)
    valid_folder_dirs = [p for p in valid_folder.split(os.path.sep) if p.strip() != '']

    if len(valid_folder_dirs) < abs(dp):
        print(f"路径拆分后长度不足，调整路径处理方式。路径: {valid_folder}")
        valid_folder = os.path.join(valid_folder, "run_0")
        while os.path.exists(valid_folder):
            match = re.search(r'run_(\d+)$', valid_folder)
            if match:
                num = int(match.group(1)) + 1
                valid_folder = re.sub(r'run_\d+$', f'run_{num}', valid_folder)
            else:
                valid_folder += "_1"
        return valid_folder

    target_dir = valid_folder_dirs[dp]
    last_digit_start = None
    for i in range(len(target_dir) - 1, -1, -1):
        if target_dir[i].isdigit():
            last_digit_start = i
        else:
            break

    if last_digit_start is not None:
        last_digits = target_dir[last_digit_start:]
        num = int(last_digits) + 1
        valid_folder_dirs[dp] = target_dir[:last_digit_start] + str(num)
        valid_folder = os.path.join(*valid_folder_dirs)
    else:
        print(f"路径段 {target_dir} 中未找到数字，添加新的run_0")
        valid_folder = os.path.join(valid_folder, "run_0")

    if os.path.exists(valid_folder):
        return addrun(valid_folder, dp=dp)
    return valid_folder


def findbestposition(O, I_pred, mse):
    window_size = 10
    stride = 1
    min_diff = float('inf')
    best_translated_I_pred = I_pred
    for flip in [-1, -2, -1]:
        for i in range(-window_size, window_size, stride):
            for j in range(-window_size, window_size, stride):
                translated_I_pred = torch.flip(I_pred, dims=[flip])
                translated_I_pred = transforms.functional.affine(
                    translated_I_pred, translate=(i, j), angle=0, scale=1, shear=0
                )
                diff = mse(O, translated_I_pred)
                if diff.item() < min_diff:
                    min_diff = diff.item()
                    best_translated_I_pred = translated_I_pred
    return best_translated_I_pred, min_diff


def print_grad_norm(model, layers, epoch):
    print(f"\n=== Epoch {epoch + 1} 梯度范数监控 ===")
    for layer_name in layers:
        layer = getattr(model, layer_name, None)
        if not layer:
            continue
        grad_norm = 0.0
        param_count = 0
        for param in layer.parameters():
            if param.grad is not None:
                layer_grad_norm = param.grad.data.norm(2).item()
                grad_norm += layer_grad_norm **2
                param_count += 1
        if param_count > 0:
            grad_norm = grad_norm** 0.5
            print(f"{layer_name:10s} | 总梯度L2范数: {grad_norm:.6f}")
    print("====================================\n")


# -------------------------- 统一冻结阶段划分（调整epoch阈值） --------------------------
def adjust_freeze_stage(model, epoch):
    if epoch < 50:  # 第一阶段：冻结所有下采样层，训练上层
        freeze_by_names(model, ('d1', 'd2', 'd3', 'd4'))
        unfreeze_by_names(model, ('u1_img', 'u2_img', 'u3_img', 'u4_img', 'o1_img',
                                  'attn1', 'attn2', 'attn3', 'attn4'))
    elif 50 <= epoch < 100:  # 第二阶段：解冻d4，冻结d1-d3
        freeze_by_names(model, ('d1', 'd2', 'd3'))
        unfreeze_by_names(model, ('d4', 'u1_img', 'u2_img', 'u3_img', 'u4_img', 'o1_img',
                                  'attn1', 'attn2', 'attn3', 'attn4'))
    else:  # 第三阶段：解冻d3-d4，冻结d1-d2
        freeze_by_names(model, ('d1', 'd2'))
        unfreeze_by_names(model, ('d3', 'd4', 'u1_img', 'u2_img', 'u3_img', 'u4_img', 'o1_img',
                                  'attn1', 'attn2', 'attn3', 'attn4'))


# 主函数
def main(object='4', net='unet', pretrain=True, ffd=True,
         lr=5e-5, epochs=1000, NNP=0.2, model_num='1', pretrainsave=False,
         translate=True, window=True, optimizermode='adam', NNPTag=False, freq=10,
         output_root='./ablation_crop300'):
    # 1. 数据路径与参数配置
    dirnote = object + '_' + net + '_' + model_num + '_lr=' + str(lr)
    namenote = object + '_NNP=' + str(NNP) + '_NNPTag' + str(NNPTag)
    if pretrain:
        namenote = namenote + '_pretrain_'
    if ffd:
        namenote = namenote + '_ffd_'
    if window:
        namenote = namenote + '_window_'
    namenote = namenote + '_crop300'  # 标记为crop300实验

    # 2. 加载输入数据（调用修改后的readimg2net，直接输出128×128 tensor）
    O = None
    if object == '-':
        I = readimg2net('realdata/3.28_-_1_000010.tif')
    elif object == '4':
        I = readimg2net('realdata/3.28_4_1_000010.tif')
    elif object == '5':
        I = readimg2net('realdata/3.28_5_1_000010.tif')
    elif object == 'F':
        I = readimg2net('realdata/F.tif')
    elif object == 'G':
        I = readimg2net('realdata/G.tif')
    elif object == 'K':
        I = readimg2net('realdata/K.tif')
    elif object == 'N':
        I = readimg2net('realdata/N.tif')
    elif object == '6':
        I = readimg2net('realdata/F.tif')
    elif object == 'complex67':
        I = readimg2net('realdata/3.28_c67_1_000010.tif')
    elif object == 'III':
        I, O = readimg2amp('ampdata/seed2.png')
    elif object == 'pepper':
        I, O = readimg2amp('data/pepper256.bmp')
    elif object == 'celeba_B1':
        I, O = readimg2amp('data/test_celeba_29524_p.png')
    elif object == 'mnist_A1':
        I, O = readimg2amp('data/train_MNIST_128/1.png')
    elif object == 'mnist_B1':
        I, O = readimg2amp('data/test_MNIST_128/49751.png')
    elif object == 'emnist_A1':
        I, O = readimg2amp('data/train_EMNISTbinary/1.bmp')
    elif object == 'fashion_mnist_B1':
        I, O = readimg2amp('fashion_MNIST_data/6real.png')
    elif object == 'fashion_mnist_B2':
        I, O = readimg2amp('fashion_MNIST_data/0real.png')
    elif object == 'fashion_mnist_B3':
        I, O = readimg2amp('fashion_MNIST_data/36real.png')
    else:
        I = readimg2net(f'realdata/{object}.tif')
    I = I.to(device)
    print("start train")

    # 3. 模型初始化与预训练加载
    H = realFFT()
    IH = realiFFT()

    third_stage_model_paths = {
        '1': './models/third_stage_best_image_loss.pth',
        '2': './models/best_pure_fixed_phase_model.pth'
    }
    model_name1 = third_stage_model_paths.get(model_num, './models/third_stage_best_image_loss.pth')
    model_name2 = './fashion-models/swinir/checkpoint_lr:0.001000_epochs:61_v4v.pth.tar'

    main_net = None
    if net == 'unet':
        main_net = UNet(
            in_channels=2,
            phase_guided=False,
            dim_x=128,
            dim_y=128,
            batch_size=1,
            activation='relu'
        ).to(device)

        if pretrain:
            pretrained_dict = torch.load(model_name1, map_location=device)
            filtered_keys = [k for k in pretrained_dict.keys() if not any(
                keyword in k for keyword in
                ['phase_guide', 'u1_phase', 'u2_phase', 'u3_phase', 'u4_phase', 'o2_phase', 'phase_scale']
            )]
            filtered_dict = {k: pretrained_dict[k] for k in filtered_keys}
            main_net.load_state_dict(filtered_dict, strict=False)
            print(f"成功加载预训练模型：{model_name1}，过滤相位分支参数 {len(pretrained_dict) - len(filtered_dict)} 个")

    elif net == 'swinir' and 'SwinIR' in sys.modules:
        main_net = SwinIR(img_size=128, patch_size=3, in_chans=1,
                          embed_dim=96, depths=[6, 6, 6, 6], num_heads=[6, 6, 6, 6],
                          window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                          drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                          norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                          use_checkpoint=False, upscale=1, img_range=1., upsampler='', resi_connection='1conv').to(device)
        if pretrain:
            main_net.load_state_dict(torch.load(model_name2, map_location=device))

    else:
        main_net = UNet(
            in_channels=2,
            phase_guided=False,
            dim_x=128,
            dim_y=128,
            batch_size=1
        ).to(device)

    # 4. FFDNet逻辑
    ffdnet = None
    if ffd and 'ffdnet' in sys.modules:
        ffdnet = FFDNet(num_input_channels=1).to(device)
        model_fn = './ffdnet/models/net_gray.pth'
        state_dict = torch.load(model_fn, map_location=device)
        ffdnet = torch.nn.parallel.DataParallel(ffdnet, device_ids=[0]).to(device)
        ffdnet.load_state_dict(state_dict)

    # 5. 损失函数与优化器
    mse = nn.MSELoss().to(device)
    SSIM0 = SSIM().to(device)
    PSNR0 = PSNR().to(device)

    # 统一学习率，所有层用同一lr
    if optimizermode == 'adam':
        optimizer = torch.optim.Adam(main_net.parameters(), lr=lr, betas=(0.8, 0.999))
    elif optimizermode == 'adamw':
        optimizer = torch.optim.AdamW(main_net.parameters(), lr=lr)
    else:
        optimizer = torch.optim.Adam(main_net.parameters(), lr=lr, betas=(0.8, 0.999))

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.2,
        patience=50,
        cooldown=50,
        threshold=0.001,
        min_lr=1e-7,
    )

    # 6. 训练记录与目录
    best_vmse = float('inf')
    best_epoch = 0
    history = hl.History()
    canvas = hl.Canvas()
    mkdir(f'{output_root}/' + dirnote + '/loss/')
    losstxt = (f'{output_root}/' + dirnote + '/loss/' + namenote + '.txt')
    valid_folder = f'{output_root}/' + dirnote + '/out/' + namenote + 'run_0/'
    result_folder = f'{output_root}/' + dirnote + '/result/'
    mkdir(result_folder)
    valid_folder = addrun(valid_folder)
    mkdir(valid_folder)
    torchname = 'best_' + namenote + '.pth'

    # 7. 输入处理：readimg2net 已输出 128×128，直接构建双通道输入
    I_in_diffraction = I.to(device)
    fixed_phase = torch.ones_like(I_in_diffraction, device=device, dtype=torch.float32) * 1.0
    I_in = torch.cat([I_in_diffraction, fixed_phase], dim=1)  # 拼接为2通道输入：(1,2,128,128)
    I_in = I_in.to(device=device, dtype=torch.float32)
    main_net.train()  # 全局设为训练模式，BatchNorm统计量自动更新

    # FFT输出尺寸（与预处理中间分辨率300×300对齐，保留更多频域信息）
    fft_out_size = 300

    # 将原始衍射图 I 从 128×128 resize 到 300×300，作为 FFT 损失的目标
    I_np = I.cpu().numpy().squeeze()  # (128, 128)
    I_300 = cv2.resize(I_np, (300, 300), interpolation=cv2.INTER_AREA)
    I_300 = torch.from_numpy(I_300).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,300,300)

    # 8. 训练循环
    for epoch in range(epochs):
        adjust_freeze_stage(main_net, epoch)
        optimizer.zero_grad()

        # 前向传播
        output_img, _, _, _ = main_net(I_in.to(device))
        I_pred = output_img

        # NNP处理
        if not NNP == 0:
            S, g1 = LF_NNPsupport(I_pred, NNP)
            if NNPTag:
                I1_test, P1 = H(g1, torch.ones_like(g1), fft_out_size)
                g1_tag, _ = IH(I1_test, P1, 128)
                I_pred = g1 * (g1_tag >= 0) * S
            else:
                I_pred = g1 * S

        # 损失计算 — FFT输出尺寸 300×300，与新物理增强2.py一致
        I1, P1 = H(I_pred.to(device), torch.ones_like(I_pred).to(device), fft_out_size, window=window)
        total_loss = mse(I1.to(device), I_300.double())

        # 反向传播
        total_loss.backward()
        optimizer.step()

        # 重建损失计算与最佳模型更新
        vmse = float('inf')
        psnr = 0.0
        ssim = 0.0
        if O is not None:
            if translate:
                translated_I_pred, vmse = findbestposition(O.to(device), I_pred.to(device), mse)
            else:
                translated_I_pred = I_pred.to(device)
                vmse = mse(O.to(device), translated_I_pred.to(device))
            psnr = PSNR0(O.to(device), translated_I_pred)
            ssim = SSIM0(O.to(device), translated_I_pred)

            # 使用验证损失更新学习率调度器
            scheduler.step(vmse)

            if vmse < best_vmse:
                best_vmse = vmse
                best_SSIM = ssim
                best_PSNR = psnr
                best_epoch = epoch
                I_pred_best = I_pred
                translated_I_pred_best = translated_I_pred
                resultname = namenote + 'VMSE=%.4g,SSIM=%.4g,PSNR=%.4g,epoch=%d' % (
                    best_vmse, best_SSIM, best_PSNR, best_epoch) + '.png'
                torch.save(main_net.state_dict(), valid_folder + torchname)

            with open(losstxt, "a") as f:
                current_lr = optimizer.param_groups[0]['lr']
                print(
                    'iteration:epoch=>%d, lr=%.6f, total_loss=%.3g, VMSE=%.4g, SSIM=%.4g, PSNR=%.4g, best_epoch=%d, best_VMSE=%.3g'
                    % (epoch + 1, current_lr, total_loss.item(),
                       vmse, ssim, psnr, best_epoch, best_vmse),
                    file=f)
            if pretrainsave and epoch == 0:
                torchvision.utils.save_image(I_pred,
                                             result_folder + namenote + 'VMSE=%.4g,SSIM=%.4g,PSNR=%.4g,epoch%d.png' % (
                                                 vmse, ssim.item(), psnr.item(), epoch))

        else:
            # 当没有验证集时，使用训练损失更新学习率调度器
            scheduler.step(total_loss)

            if total_loss < best_vmse:
                best_vmse = total_loss
                best_epoch = epoch
                I_pred_best = I_pred
                resultname = namenote + 'epoch=%d' % (best_epoch) + '.png'
                torch.save(main_net.state_dict(), valid_folder + torchname)

            with open(losstxt, "a") as f:
                current_lr = optimizer.param_groups[0]['lr']
                print(
                    'iteration:epoch=>%d, lr=%.6f, total_loss=%.3g, best_epoch=%d, best_VMSE=%.3g'
                    % (epoch + 1, current_lr, total_loss.item(),
                       best_epoch, best_vmse), file=f)
            if pretrainsave and epoch == 0:
                torchvision.utils.save_image(I_pred, result_folder + namenote + 'epoch%d.png' % (epoch))

        # 梯度监控
        if epoch % 5 == 0 and net == 'unet':
            print_grad_norm(main_net, ['d3', 'd4', 'u1_img', 'u2_img', 'o1_img'], epoch)

        # 训练记录与可视化
        if epoch % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            history.log(epoch + 1,
                        train_loss=best_vmse,
                        total_loss=total_loss.item(),
                        learning_rate=current_lr,
                        out=I_pred.detach().cpu().squeeze().squeeze().numpy(),
                        Fourier=I1.detach().cpu().squeeze().squeeze().numpy())
            history.progress()

            with canvas:
                canvas.draw_plot([history["train_loss"], history["total_loss"]], ylabel='loss')
                canvas.draw_plot(history["learning_rate"], ylabel='learning rate')
                canvas.draw_image(history["out"], limit=5)
                canvas.draw_image(history["Fourier"], limit=5)

        # 保存中间结果
        if epoch % freq == 0:
            torchvision.utils.save_image(I_pred, valid_folder + str(epoch) + '.png')

        # 打印训练进度
        if epoch % 5 == 0 and O is not None:
            current_lr = optimizer.param_groups[0]['lr']
            print(
                'iteration:epoch=>%d, lr=%.6f, total_loss=%.3g, vmse=%.4g, SSIM=%.4g, PSNR=%.4g, best_epoch=%d, best_VMSE=%.3g'
                % (epoch + 1, current_lr, total_loss.item(),
                   vmse, ssim, psnr, best_epoch, best_vmse))

    # 9. 保存最终结果
    torchvision.utils.save_image(I_pred_best, result_folder + resultname)
    torchvision.utils.save_image(I_pred_best, valid_folder + resultname)


if __name__ == '__main__':
    for model_num in ['2', ]:
        for target in ['diffraction_300x300_000004', ]:
            print(f"\n{'='*60}")
            print(f"Processing: model={model_num}, target={target}")
            print(f"{'='*60}")
            main(object=target, net='unet', model_num=model_num, optimizermode='adam',
                 pretrain=True, ffd=False, lr=1e-4, epochs=300,
                 NNP=0, NNPTag=False, freq=10, pretrainsave=True, translate=True, window=True,
                 output_root=f'./results_crop300_model{model_num}')
    print('All Done!')
