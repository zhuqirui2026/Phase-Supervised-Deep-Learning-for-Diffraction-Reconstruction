import time
import math
import hiddenlayer as hl
import torch.multiprocessing as mp
import os

# 解决CUDA多进程冲突
mp.set_start_method('spawn', force=True)

import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import random_split
from torch import nn
from torch.utils.data import DataLoader

from model.unet import UNet  # 依赖修改后的UNet（支持phase_guided开关）
from generate_datasets import mnist_dataset
# -------------------------- 修改1：删除学习率调度器导入（不再使用CosineAnnealingLR） --------------------------
# from torch.optim.lr_scheduler import CosineAnnealingLR


def normalized_phase_loss(pred, target):
    """针对[-π, π]归一化相位的损失函数"""
    diff = pred - target
    return torch.mean(diff ** 2)


# 关键：定义collate_fn在数据加载阶段修正类型和设备（不修改数据集）
def collate_fn(batch):
    """将数据集返回的数据强制转为CPU上的float32，适配pin_memory"""
    A_real_list, I_list, phase_img_list = zip(*batch)
    # 强制转换为CPU上的float32（无论数据集返回什么类型/设备）
    A_real = torch.stack([x.cpu().float() for x in A_real_list])
    I = torch.stack([x.cpu().float() for x in I_list])
    phase_img = torch.stack([x.cpu().float() for x in phase_img_list])
    return A_real, I, phase_img


# -------------------------- 新增：相位参数过滤函数（核心修改1） --------------------------
def filter_phase_params(state_dict):
    """
    过滤前两阶段模型中与相位分支相关的参数，适配phase_guided=False的模型
    匹配UNet中相位分支的参数名：phase_guide、u1_phase~u4_phase、o2_phase、phase_scale
    """
    phase_param_keys = []
    for key in state_dict.keys():
        if any([
            "phase_guide" in key,    # 相位引导模块参数
            "u1_phase" in key,       # 相位解码器上采样层参数
            "u2_phase" in key,
            "u3_phase" in key,
            "u4_phase" in key,
            "o2_phase" in key,       # 相位输出层参数
            "phase_scale" in key     # 相位缩放参数
        ]):
            phase_param_keys.append(key)
    # 删除所有相位相关参数，仅保留编码器+图像分支的参数
    for key in phase_param_keys:
        del state_dict[key]
    return state_dict


def main():
    # 初始化设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.empty_cache()
    cudnn.benchmark = True  # 加速训练

    # 数据参数（与原代码一致）
    data_folder = './train_MNIST_128/'
    crop_size = 128
    fourier_size = 300

    # 学习参数（与原代码一致，仅删除调度器相关）
    batch_size = 16  # RTX 4090显存充足，增大批次加速训练
    initial_epochs =100
    transition_epochs = 50
    additional_epochs = 50
    third_epochs = 100  # 第三阶段轮次
    total_phase12 = initial_epochs + transition_epochs + additional_epochs
    total_epochs = total_phase12 + third_epochs  # 总轮次包含第三阶段

    # -------------------------- 第一、二阶段：phase_guided=True（与原代码一致） --------------------------
    print("开始第一、二阶段训练（相位分支开启，真实相位引导）...")
    # 初始化相位分支开启的模型
    net = UNet(
        phase_guided=True,    # 前两阶段开启相位分支
        use_residual=False,
        dim_x=crop_size,
        dim_y=crop_size,
        in_channels=2
    ).to(device)

    # 加载数据集（与原代码一致）
    custom_dataset = mnist_dataset(data_folder, crop_size, fourier_size)
    train_dataset, test_dataset = random_split(
        custom_dataset,
        [int(len(custom_dataset) * 0.9), len(custom_dataset) - int(len(custom_dataset) * 0.9)],
        generator=torch.manual_seed(0)
    )

    # 数据加载器（与原代码一致）
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collate_fn
    )

    # 训练记录（与原代码一致）
    history = hl.History()
    canvas = hl.Canvas()

    # -------------------------- 修改2：删除第一、二阶段的CosineAnnealingLR调度器定义 --------------------------
    # 优化器（保持初始学习率5e-4，不附加调度器）
    initial_lr = 5e-5
    optimizer = torch.optim.Adam(net.parameters(), lr=initial_lr, betas=(0.8, 0.999))
    # 原调度器代码已删除：scheduler_global = CosineAnnealingLR(optimizer, T_max=total_phase12, eta_min=1e-6)

    # 记录最佳指标（前两阶段，与原代码一致）
    best_total_loss = float('inf')
    best_image_loss = float('inf')

    # 第一、二阶段训练循环（删除调度器step()调用）
    for epoch in range(total_phase12):
        # 判断当前阶段
        if epoch < initial_epochs:
            training_phase = "initial"
        elif initial_epochs <= epoch < initial_epochs + transition_epochs:
            training_phase = "transition"
        else:
            training_phase = "additional"

        net.train()
        epoch_total_loss = 0.0
        epoch_image_loss = 0.0
        epoch_phase_loss = 0.0
        current_lr = optimizer.param_groups[0]['lr']  # 验证学习率（始终为5e-4）

        for i, (A_real, I, phase_img) in enumerate(train_loader):
            # 数据预处理
            I = I.to(device, non_blocking=True)
            A_real = A_real.to(device, non_blocking=True)
            phase_img = phase_img.to(device, non_blocking=True)

            # 前向传播（相位分支开启，输出图像+相位）
            optimizer.zero_grad()
            inputs = torch.cat([A_real, phase_img], dim=1)
            image_pred, phase_pred = net(inputs)

            # 计算损失（含相位损失）
            image_loss = nn.MSELoss()(image_pred, I)
            phase_loss = normalized_phase_loss(phase_pred, phase_img)

            if training_phase == "initial":
                lambda_phase = 0.3 * (epoch / initial_epochs)
                total_loss = (1 - lambda_phase) * image_loss + lambda_phase * phase_loss
            elif training_phase == "transition":
                transition_progress = (epoch - initial_epochs) / transition_epochs
                lambda_phase = 0.3 * (1 - transition_progress)
                total_loss = (1 - lambda_phase) * image_loss + lambda_phase * phase_loss
            else:
                lambda_phase = 0.0
                total_loss = image_loss

            # 反向传播与优化
            total_loss.backward()
            optimizer.step()

            # 累计损失
            epoch_total_loss += total_loss.item()
            epoch_image_loss += image_loss.item()
            epoch_phase_loss += phase_loss.item()

            # 日志记录与可视化（每50步）
            if i % 50 == 0:
                history.log(
                    (epoch + 1, (i, len(train_loader))),
                    train_loss=total_loss.item(),
                    image_loss=image_loss.item(),
                    phase_loss=phase_loss.item(),
                    lr=current_lr,  # 记录固定学习率
                    net_in=I.detach().cpu()[0, 0].numpy(),
                    out=image_pred.detach().cpu()[0, 0].numpy(),
                    real=A_real.detach().cpu()[0, 0].numpy(),
                    phase_in=phase_img.detach().cpu()[0, 0].numpy(),
                    training_phase=training_phase
                )
                history.progress()

                with canvas:
                    canvas.draw_plot(
                        [history["train_loss"], history["image_loss"], history["phase_loss"]],
                        ylabel='Loss'
                    )
                    canvas.draw_plot(history["lr"], ylabel='Learning Rate')  # 学习率曲线为水平线
                    canvas.draw_image(history["net_in"])
                    canvas.draw_image(history["phase_in"])
                    canvas.draw_image(history["out"])
                    canvas.draw_image(history["real"])

                # 打印训练信息（包含固定学习率）
                print(
                    f'轮次={epoch + 1}/{total_phase12}, 阶段={training_phase}, '
                    f'步骤={i}/{len(train_loader)}, 总损失={total_loss.item():.6f}, '
                    f'图像损失={image_loss.item():.6f}, 相位损失={phase_loss.item():.6f}, '
                    f'学习率={current_lr:.8f}'  # 始终显示5e-4
                )

        # -------------------------- 修改3：删除第一、二阶段的调度器step()调用（不再调整学习率） --------------------------
        # 原调度器代码已删除：scheduler_global.step()

        # 计算平均损失
        avg_total_loss = epoch_total_loss / len(train_loader)
        avg_image_loss = epoch_image_loss / len(train_loader)

        # 保存最佳模型（前两阶段）
        if avg_image_loss < best_image_loss:
            best_image_loss = avg_image_loss
            os.makedirs('./models', exist_ok=True)
            torch.save(net.state_dict(), './models/best_image_loss_model.pth')
            print(f'[保存] 当前最小 image_loss = {best_image_loss:.6f}')

        if avg_total_loss < best_total_loss:
            best_total_loss = avg_total_loss
            os.makedirs('./models/checkpoint', exist_ok=True)
            torch.save(net.state_dict(), './models/checkpoint/checkpoint_fourier_recon_net_mnist.pth')

        os.makedirs('./evaluation', exist_ok=True)
        canvas.save('./evaluation/training_progress_smooth.png')
        print(f'[轮次结束] 最佳总损失 = {best_total_loss:.6f}；最佳图像损失 = {best_image_loss:.6f}')

    # -------------------------- 第三阶段：核心修改（phase_guided=False，关闭相位分支） --------------------------
    print("\n开始第三阶段训练（相位分支关闭，全一相位替代有效相位）...")

    # 1. 初始化相位分支关闭的模型（核心修改2）
    net_third = UNet(
        phase_guided=False,   # 关键：第三阶段关闭相位分支
        use_residual=False,
        dim_x=crop_size,
        dim_y=crop_size,
        in_channels=2         # 仍保持2通道输入（衍射图+全一相位占位）
    ).to(device)

    # 2. 加载前两阶段最佳模型，过滤相位参数（核心修改3）
    pretrained_state = torch.load(
        './models/best_image_loss_model.pth',
        map_location=device,
        weights_only=True
    )
    # 过滤相位相关参数，仅保留编码器+图像分支的参数
    filtered_state = filter_phase_params(pretrained_state)
    # 加载过滤后的参数（strict=False：允许仅匹配部分参数，忽略相位分支参数）
    net_third.load_state_dict(filtered_state, strict=False)
    print("第三阶段模型加载完成：已过滤相位分支参数，仅保留图像重建相关参数")

    # -------------------------- 修改4：删除第三阶段的CosineAnnealingLR调度器定义 --------------------------
    # 第三阶段优化器（保持初始学习率5e-4，不附加调度器）
    third_lr = 5e-5  # 与前两阶段一致的固定学习率
    optimizer_third = torch.optim.Adam(
        net_third.parameters(),  # 优化关闭相位分支后的模型参数
        lr=third_lr,
        betas=(0.8, 0.999)
    )
    # 原调度器代码已删除：scheduler_third = CosineAnnealingLR(optimizer_third, T_max=third_epochs, eta_min=1e-6)

    # 4. 第三阶段最佳指标记录（与原代码逻辑一致）
    best_third_total_loss = float('inf')
    best_third_image_loss = float('inf')
    fixed_phase_value = 1.0  # 全一相位占位（无意义，仅凑2通道输入）

    # 第三阶段训练循环（删除调度器step()调用）
    for epoch in range(third_epochs):
        net_third.train()  # 用关闭相位分支的模型训练
        epoch_total_loss = 0.0
        epoch_image_loss = 0.0
        current_lr = optimizer_third.param_groups[0]['lr']  # 验证学习率（始终为5e-4）

        for i, (A_real, I, _) in enumerate(train_loader):  # 忽略原始相位数据
            # 数据预处理（与原代码一致）
            A_real = A_real.to(device, non_blocking=True)
            I = I.to(device, non_blocking=True)

            # 创建全一相位张量（与原代码一致，仅为占位）
            fixed_phase = torch.full(
                size=(A_real.size(0), 1, A_real.size(2), A_real.size(3)),
                fill_value=fixed_phase_value,
                dtype=torch.float32,
                device=device
            )

            # 前向传播（核心修改4：用net_third，相位输出为None，仅取图像输出）
            optimizer_third.zero_grad()
            inputs = torch.cat([A_real, fixed_phase], dim=1)
            image_pred, _ = net_third(inputs)  # 第二个返回值为None，直接忽略

            # 计算损失（仅图像损失，与原代码一致）
            image_loss = nn.MSELoss()(image_pred, I)
            total_loss = image_loss  # 第三阶段只优化图像损失

            # 反向传播与优化（用optimizer_third优化net_third）
            total_loss.backward()
            optimizer_third.step()

            # 累计损失
            epoch_total_loss += total_loss.item()
            epoch_image_loss += image_loss.item()

            # 日志记录与可视化（与原代码一致，仅用net_third的输出）
            if i % 50 == 0:
                history.log(
                    (total_phase12 + epoch + 1, (i, len(train_loader))),
                    train_loss=total_loss.item(),
                    image_loss=image_loss.item(),
                    lr=current_lr,  # 记录固定学习率
                    net_in=I.detach().cpu()[0, 0].numpy(),
                    out=image_pred.detach().cpu()[0, 0].numpy(),
                    real=A_real.detach().cpu()[0, 0].numpy(),
                    phase_in=fixed_phase.detach().cpu()[0, 0].numpy(),
                    training_phase="third"
                )
                history.progress()

                with canvas:
                    canvas.draw_plot(
                        [history["train_loss"], history["image_loss"]],
                        ylabel='Loss'
                    )
                    canvas.draw_plot(history["lr"], ylabel='Learning Rate')  # 学习率曲线为水平线
                    canvas.draw_image(history["net_in"])
                    canvas.draw_image(history["phase_in"])
                    canvas.draw_image(history["out"])
                    canvas.draw_image(history["real"])

                # 打印训练信息（包含固定学习率）
                print(
                    f'轮次={total_phase12 + epoch + 1}/{total_epochs}, 阶段=third, '
                    f'步骤={i}/{len(train_loader)}, 总损失={total_loss.item():.6f}, '
                    f'图像损失={image_loss.item():.6f}, 学习率={current_lr:.8f}'  # 始终显示5e-4
                )

        # -------------------------- 修改5：删除第三阶段的调度器step()调用（不再调整学习率） --------------------------
        # 原调度器代码已删除：scheduler_third.step()

        # 计算平均损失（与原代码一致）
        avg_total_loss = epoch_total_loss / len(train_loader)
        avg_image_loss = epoch_image_loss / len(train_loader)

        # 保存第三阶段最佳模型（与原代码一致，仅保存net_third的参数）
        if avg_image_loss < best_third_image_loss:
            best_third_image_loss = avg_image_loss
            os.makedirs('./models', exist_ok=True)
            torch.save(net_third.state_dict(), './models/third_stage_best_image_loss.pth')
            print(f'[保存] 第三阶段当前最小 image_loss = {best_third_image_loss:.6f}')

        if avg_total_loss < best_third_total_loss:
            best_third_total_loss = avg_total_loss
            os.makedirs('./models/checkpoint', exist_ok=True)
            torch.save(net_third.state_dict(), './models/checkpoint/third_stage_checkpoint.pth')

        # 保存训练进度可视化（与原代码一致）
        os.makedirs('./evaluation', exist_ok=True)
        canvas.save('./evaluation/third_stage_training_progress.png')
        print(f'[轮次结束] 第三阶段最佳总损失 = {best_third_total_loss:.6f}；最佳图像损失 = {best_third_image_loss:.6f}')

    # 保存第三阶段最终模型（保存net_third）
    torch.save(net_third.state_dict(), './models/final_fixed_phase_model.pth')
    print("第三阶段训练完成！最终模型已保存（相位分支关闭，适配全一相位输入）。")


if __name__ == '__main__':
    main()