import argparse
import copy
import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score, cohen_kappa_score, confusion_matrix

# 引入所需的数据集加载模块和模型模块
from datasets import speech_dataset
from models import model_for_speech

def str2bool(v):
    return v.lower() in ('yes', 'true', 't', 'y', '1')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test-Time Training Adaptation")
    parser.add_argument('--cuda', type=int, default=0, help='cuda device index')
    parser.add_argument('--downstream_dataset', type=str, default='BCIC2020-3',
                        help='name of the downstream dataset')
    parser.add_argument('--datasets_dir', type=str, default='/work/projects/project02629/datasets/processed/BCIC2020-3/processed',
                        help='path to the processed dataset directory')
    parser.add_argument('--num_of_classes', type=int, default=5, help='number of classes (use correct value for dataset)')
    parser.add_argument('--classifier', type=str, default='all_patch_reps',
                        help='classifier head type (should match model trained configuration)')
    parser.add_argument('--use_pretrained_weights', type=str2bool, default=True,
                        help='whether to load foundation model weights before fine-tuned weights')
    parser.add_argument('--foundation_dir', type=str, default='pretrained_weights/pretrained_weights.pth',
                        help='path to foundation model weights')
    parser.add_argument('--model_path', type=str, required=True, help='path to fine-tuned model weights (.pth file)')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size for test loader (default 1 for TTT)')
    parser.add_argument('--ttt_lr', type=float, default=None, help='learning rate for test-time training step (default: use training lr)')
    parser.add_argument('--ttt_steps', type=int, default=1,
                        help='Number of Test-Time Training self-supervised update steps per test sample (default: 1).')
    parser.add_argument('--pretext', type=str, default='band', help='self-supervised task(s) for TTT [none, band, amp, phase, all]')
    parser.add_argument('--online', type=str2bool, default=False, help='whether to use online (cumulative) adaptation across test samples')
    parser.add_argument('--pretext_weight_band', type=float, default=0.3)
    parser.add_argument('--pretext_weight_amp', type=float, default=0.6)
    parser.add_argument('--pretext_weight_phase', type=float, default=0.6)

    args = parser.parse_args()

    # 如果下游数据集是BCIC2020-3，设置正确的类别数（5 类）
    if args.downstream_dataset == 'BCIC2020-3':
        args.num_of_classes = 5

    # 固定CUDA设备
    torch.cuda.set_device(args.cuda)

    # 准备数据集和模型
    load_dataset = speech_dataset.LoadDataset(args)
    data_loader = load_dataset.get_data_loader() 
    # DataLoader的batch_size为1，逐样本迭代
    test_loader = DataLoader(
        data_loader['test'].dataset,
        batch_size=1, shuffle=False,
        collate_fn=data_loader['test'].dataset.collate
    )

    model = model_for_speech.Model(args)
    # 不加载预训练基础权重（直接用finetuned权重）
    model = model.cuda()
    args.use_pretrained_weights = False
    # 加载微调后的模型参数
    model.load_state_dict(torch.load(args.model_path, map_location=f'cuda:{args.cuda}'))
    model.eval()  # 模型设为eval模式以禁用Dropout等
    print("Loaded model weights from", args.model_path)

    # 准备评估指标收集
    truths = []
    preds = []
    
    # 确定要使用的自监督任务列表
    if args.pretext == 'none':
        task_list = []
    elif args.pretext == 'all':
        task_list = ['band', 'amp', 'phase']
    else:
        task_list = [args.pretext]

    # 遍历测试集中每个样本
    for data, label in test_loader:
        # data: (1, 64, 3, 200), label: (1)
        x = data.cuda()
        y_true = label.item()
        truths.append(y_true)

        if len(task_list) == 0 or args.ttt_steps <= 0:
            # 无自监督任务或步数为0，直接进行推理
            model.eval()
            with torch.no_grad():
                logits = model(x)  # 分类模型直接预测
                pred_label = torch.argmax(logits, dim=-1).item()
            preds.append(pred_label)
            continue
        
        # 保存模型当前权重，以便后续恢复（如果非 online 模式）
        if not args.online:
            original_state = copy.deepcopy(model.state_dict())

        # 单步更新
        # 冻结主任务分类头，仅更新骨干网络和Band预测头
        for param in model.classifier.parameters():
            param.requires_grad = False
        # 允许更新 自监督任务头
        model.train()  # 启用训练模式以确保梯度计算（不改变BN, GN统计，因为GN无状态）
        # 准备优化器
        adapt_lr = args.ttt_lr if args.ttt_lr is not None else args.lr if hasattr(args, 'lr') else 1e-4
        optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=adapt_lr)
        # optimizer.zero_grad()
        # # 生成自监督任务数据：对当前样本去除随机频带
        # b, ch, seg, pts = x.shape  # b=1
        # x_flat = x.view(b, ch, seg*pts)  # 展平成 (1, 64, 600)
        # sfreq_tensor = torch.tensor([200], device=x.device)
        # # 单步更新
        # fx, band_idx = model.band.reject_band(x_flat, sfreq_tensor)
        # band_label = torch.tensor([band_idx], device=x.device).long()
        # # 前向传播计算Band预测损失
        # feats = model.backbone(fx.view(b, ch, seg, pts))
        # band_feats = feats.mean(dim=1)           # 平均通道维度 -> (1, 3, 200)
        # band_feats_flat = band_feats.view(b, -1) # (1, 600)
        # band_logits = model.band.classifier(band_feats_flat)  # (1, 7)
        # loss_band = F.cross_entropy(band_logits, band_label)
        # # 反向传播并更新模型参数（单步）
        # loss_band.backward()
        # optimizer.step()

        # 多步更新        
        steps = max(int(args.ttt_steps), 0)
        for _ in range(steps):
            optimizer.zero_grad()
            b, ch, seg, pts = x.shape  # b=1
            x_flat = x.view(b, ch, seg*pts)  # 展平成 (1, 64, 600)
            if args.pretext == 'band':
                # 对当前样本去除一个随机频带
                sfreq_tensor = torch.tensor([200], device=x.device)
                fx, band_idx = model.band.reject_band(x_flat, sfreq_tensor)  # fx shape: (1, ch, seg*pts)
                band_label = torch.tensor([band_idx], device=x.device).long()
                feats = model.backbone(fx.view(b, ch, seg, pts))
                band_feats = feats.mean(dim=1)             # 平均通道维度 -> (1, seg, 200)
                band_feats_flat = band_feats.view(b, -1)   # (1, seg*d)
                band_logits = model.band.classifier(band_feats_flat)  # (1, 7)
                loss = F.cross_entropy(band_logits, band_label)
            elif args.pretext == 'amp':
                # 对当前样本应用随机幅度缩放
                x_scaled, scale_label = model.amp.scale_amp(x_flat)
                amp_label = torch.tensor([scale_label], device=x.device).long()
                feats = model.backbone(x_scaled.view(b, ch, seg, pts))
                amp_feats = feats.mean(dim=1)
                amp_feats_flat = amp_feats.view(b, -1)
                amp_logits = model.amp.classifier(amp_feats_flat)  # (1, 16)
                loss = F.cross_entropy(amp_logits, amp_label)
            elif args.pretext == 'phase':
                # 对当前样本应用随机相位偏移
                x_shifted, phase_label = model.phase.phase_shift(x_flat)
                phase_label = torch.tensor([phase_label], device=x.device).long()
                feats = model.backbone(x_shifted.view(b, ch, seg, pts))
                phase_feats = feats.mean(dim=1)
                phase_feats_flat = phase_feats.view(b, -1)
                phase_logits = model.phase.classifier(phase_feats_flat)  # (1, 8)
                loss = F.cross_entropy(phase_logits, phase_label)
            elif args.pretext == 'all':
                sfreq_tensor = torch.tensor([200], device=x.device)
                fx, band_idx = model.band.reject_band(x_flat, sfreq_tensor)  # fx shape: (1, ch, seg*pts)
                band_label = torch.tensor([band_idx], device=x.device).long()
                feats = model.backbone(fx.view(b, ch, seg, pts))
                band_feats = feats.mean(dim=1)             # 平均通道维度 -> (1, seg, 200)
                band_feats_flat = band_feats.view(b, -1)   # (1, seg*d)
                band_logits = model.band.classifier(band_feats_flat)  # (1, 7)
                loss_band = F.cross_entropy(band_logits, band_label)
                # 对当前样本应用随机幅度缩放
                x_scaled, scale_label = model.amp.scale_amp(x_flat)
                amp_label = torch.tensor([scale_label], device=x.device).long()
                feats = model.backbone(x_scaled.view(b, ch, seg, pts))
                amp_feats = feats.mean(dim=1)
                amp_feats_flat = amp_feats.view(b, -1)
                amp_logits = model.amp.classifier(amp_feats_flat)  # (1, 16)
                loss_amp = F.cross_entropy(amp_logits, amp_label)
                # 对当前样本应用随机相位偏移
                x_shifted, phase_label = model.phase.phase_shift(x_flat)
                phase_label = torch.tensor([phase_label], device=x.device).long()
                feats = model.backbone(x_shifted.view(b, ch, seg, pts))
                phase_feats = feats.mean(dim=1)
                phase_feats_flat = phase_feats.view(b, -1)
                phase_logits = model.phase.classifier(phase_feats_flat)  # (1, 8)
                loss_phase = F.cross_entropy(phase_logits, phase_label)
                loss = (args.pretext_weight_band * loss_band +
                        args.pretext_weight_amp * loss_amp +
                        args.pretext_weight_phase * loss_phase)
            else:
                # 未指定已知的自监督任务，跳过
                continue

            # 反向传播并单步更新
            loss.backward()
            optimizer.step()

        # 恢复模型评估模式
        model.eval()
        # 用更新后的模型对原始样本进行主任务预测
        with torch.no_grad():
            logits = model(x)                    # 分类输出 (1, num_of_classes)
            pred_label = torch.argmax(logits, dim=-1).item()
        preds.append(pred_label)
        # 恢复模型参数到初始状态（不保留当前样本的更新）
        model.load_state_dict(original_state)
        # 重置参数的requires_grad状态（解冻分类头）
        for param in model.classifier.parameters():
            param.requires_grad = True

    # 计算指标：Balanced Accuracy、Cohen’s Kappa、加权F1等
    truths_arr = np.array(truths)
    preds_arr = np.array(preds)
    acc = balanced_accuracy_score(truths_arr, preds_arr)
    kappa = cohen_kappa_score(truths_arr, preds_arr)
    f1 = f1_score(truths_arr, preds_arr, average='weighted')
    cm = confusion_matrix(truths_arr, preds_arr)
    # 输出结果
    print(f"******** Results STEPS:{args.ttt_steps}, LR: {args.ttt_lr}, B: {args.batch_size} ********")
    print(f"Balanced Accuracy: {acc:.5f}, Cohen Kappa: {kappa:.5f}, Weighted F1: {f1:.5f}")
    print("Confusion Matrix:")
    print(cm)
