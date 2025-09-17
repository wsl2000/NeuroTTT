import copy
import os
from timeit import default_timer as timer

import numpy as np
import torch
from torch.nn import CrossEntropyLoss, BCEWithLogitsLoss, MSELoss
import torch.nn.functional as F
from tqdm import tqdm

from finetune_evaluator import Evaluator


class Trainer(object):
    def __init__(self, params, data_loader, model):
        self.params = params
        self.data_loader = data_loader

        self.val_eval = Evaluator(params, self.data_loader['val'])
        self.test_eval = Evaluator(params, self.data_loader['test'])

        self.model = model.cuda()
        if self.params.downstream_dataset in ['FACED', 'SEED-V', 'PhysioNet-MI', 'ISRUC', 'BCIC2020-3', 'TUEV', 'BCIC-IV-2a', 'Chisco']:
            self.criterion = CrossEntropyLoss(label_smoothing=self.params.label_smoothing).cuda()
        elif self.params.downstream_dataset in ['SHU-MI', 'CHB-MIT', 'Mumtaz2016', 'MentalArithmetic', 'TUAB']:
            self.criterion = BCEWithLogitsLoss().cuda()
        elif self.params.downstream_dataset == 'SEED-VIG':
            self.criterion = MSELoss().cuda()

        self.best_model_states = None

        backbone_params = []
        other_params = []
        for name, param in self.model.named_parameters():
            if "backbone" in name:
                backbone_params.append(param)

                if params.frozen:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
            else:
                other_params.append(param)

        if self.params.optimizer == 'AdamW':
            if self.params.multi_lr: # set different learning rates for different modules
                self.optimizer = torch.optim.AdamW([
                    {'params': backbone_params, 'lr': self.params.lr},
                    {'params': other_params, 'lr': self.params.lr * 5}
                ], weight_decay=self.params.weight_decay)
            else:
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.params.lr,
                                                   weight_decay=self.params.weight_decay)
        else:
            if self.params.multi_lr:
                self.optimizer = torch.optim.SGD([
                    {'params': backbone_params, 'lr': self.params.lr},
                    {'params': other_params, 'lr': self.params.lr * 5}
                ],  momentum=0.9, weight_decay=self.params.weight_decay)
            else:
                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.params.lr, momentum=0.9,
                                                 weight_decay=self.params.weight_decay)

        self.data_length = len(self.data_loader['train'])
        self.optimizer_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.params.epochs * self.data_length, eta_min=1e-6
        )
        print(self.model)

    def train_for_multiclass(self):
        f1_best = 0
        kappa_best = 0
        acc_best = 0
        cm_best = None
        alt_flag = False  # 用于在'all'模式下交替主任务和自监督任务更新
        for epoch in range(self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []
            for x, y in tqdm(self.data_loader['train'], mininterval=10):
                self.optimizer.zero_grad()
                x = x.cuda()
                y = y.cuda()
                pred = self.model(x)
                if self.params.downstream_dataset == 'ISRUC':
                    loss_class = self.criterion(pred.transpose(1, 2), y)
                else:
                    loss_class = self.criterion(pred, y)
                # Band
                if self.params.pretext == 'band':
                    # (batch, channels, total_time)
                    b, ch, seg, pts = x.shape  # seg=3, pts=200, ch=64
                    x_flat = x.view(b, ch, seg*pts)  # (b, 64, 600)
                    # 为每个样本生成带通滤波并计算Band损失
                    filtered_x = torch.zeros_like(x_flat)
                    band_labels = []
                    sfreq_tensor = torch.tensor([200], device=x.device)  # 采样率（200Hz）
                    for i in range(b):
                        # 随机去除一个频带
                        fx_i, band_idx = self.model.band.reject_band(x_flat[i].unsqueeze(0), sfreq_tensor)
                        filtered_x[i] = fx_i
                        band_labels.append(band_idx)
                    band_labels = torch.tensor(band_labels, device=x.device).long()
                    # 经backbone提取特征后计算Band任务预测
                    feats = self.model.backbone(filtered_x.view(b, ch, seg, pts))
                    band_feats = feats.mean(dim=1)               # 在通道维度上平均 (b, 3, 200)
                    band_feats_flat = band_feats.view(b, -1)     # (b, 600)
                    band_logits = self.model.band.classifier(band_feats_flat)  # (b, 7) 7个频带类别
                    loss_band = F.cross_entropy(band_logits, band_labels)
                    loss = loss_class + self.params.pretext_weight_band * loss_band
                elif self.params.pretext == 'amp':
                    # 将输入展开为 (batch, channels, total_time)
                    b, ch, seg, pts = x.shape
                    x_flat = x.view(b, ch, seg * pts)
                    # 为每个样本应用随机幅度缩放并计算 Amp 任务损失
                    scaled_x = torch.zeros_like(x_flat)
                    amp_labels = []
                    for i in range(b):
                        x_scaled_i, scale_label = self.model.amp.scale_amp(x_flat[i].unsqueeze(0))
                        scaled_x[i] = x_scaled_i
                        amp_labels.append(scale_label)
                    amp_labels = torch.tensor(amp_labels, device=x.device).long()
                    feats = self.model.backbone(scaled_x.view(b, ch, seg, pts))
                    amp_feats = feats.mean(dim=1)
                    amp_feats_flat = amp_feats.view(b, -1)
                    amp_logits = self.model.amp.classifier(amp_feats_flat)  # (b, 16)
                    loss_amp = F.cross_entropy(amp_logits, amp_labels)
                    loss = loss_class + self.params.pretext_weight_amp * loss_amp
                elif self.params.pretext == 'phase':
                    # 将输入展开为 (batch, channels, total_time)
                    b, ch, seg, pts = x.shape
                    x_flat = x.view(b, ch, seg * pts)
                    # 为每个样本应用随机相位偏移并计算 Phase 任务损失
                    shifted_x = torch.zeros_like(x_flat)
                    phase_labels = []
                    for i in range(b):
                        x_shifted_i, phase_label = self.model.phase.phase_shift(x_flat[i].unsqueeze(0))
                        shifted_x[i] = x_shifted_i
                        phase_labels.append(phase_label)
                    phase_labels = torch.tensor(phase_labels, device=x.device).long()
                    feats = self.model.backbone(shifted_x.view(b, ch, seg, pts))
                    phase_feats = feats.mean(dim=1)
                    phase_feats_flat = phase_feats.view(b, -1)
                    phase_logits = self.model.phase.classifier(phase_feats_flat)  # (b, 8)
                    loss_phase = F.cross_entropy(phase_logits, phase_labels)
                    loss = loss_class + self.params.pretext_weight_phase * loss_phase
                elif self.params.pretext == 'reverse':
                    # 将输入展开为 (batch, channels, total_time)
                    b, ch, seg, pts = x.shape
                    x_flat = x.view(b, ch, seg * pts)         # Flatten to (b, 64, total_time)
                    flipped_x = torch.zeros_like(x_flat)      # Placeholder for flipped data
                    reverse_labels = []
                    for i in range(b):
                        # Randomly flip all channels for sample i
                        x_flip_i, flip_label = self.model.reverse.flip_all_or_not(x_flat[i].unsqueeze(0))
                        flipped_x[i] = x_flip_i
                        reverse_labels.append(flip_label)
                    reverse_labels = torch.tensor(reverse_labels, device=x.device).long()
                    # Forward through backbone and reverse classifier
                    feats = self.model.backbone(flipped_x.view(b, ch, seg, pts))
                    reverse_feats = feats.mean(dim=1)                     # average over channel dim
                    reverse_feats_flat = reverse_feats.view(b, -1)
                    reverse_logits = self.model.reverse.classifier(reverse_feats_flat)  # (b, 2)
                    loss_reverse = F.cross_entropy(reverse_logits, reverse_labels)
                    # Combine main task loss and reverse loss
                    loss = loss_class + self.params.pretext_weight_reverse * loss_reverse
                elif self.params.pretext == 'jigsaw':
                    b, ch, seg, pts = x.shape
                    x_flat = x.view(b, ch, seg * pts)
                    x_jig, jig_labels = self.model.jigsaw.make_symmetry(x_flat)  # (B,C,T), (B,)
                    feats_jig = self.model.backbone(x_jig.view(b, ch, seg, pts))
                    feats_jig_flat = feats_jig.mean(dim=1).view(b, -1)           # (B, 3*200)
                    loss_jig, _ = self.model.jigsaw.loss_from_features(feats_jig_flat, jig_labels)
        
                    loss = loss_class + self.params.pretext_weight_jigsaw * loss_jig
                elif self.params.pretext == 'all':
                    if alt_flag:
                        # 自监督任务步：同时计算 Band、Amp、Phase 三个任务的损失
                        b, ch, seg, pts = x.shape
                        x_flat = x.view(b, ch, seg * pts)
                        # Band 任务
                        # filtered_x = torch.zeros_like(x_flat)
                        # band_labels = []
                        # sfreq_tensor = torch.tensor([200], device=x.device)
                        # for i in range(b):
                        #     fx_i, band_idx = self.model.band.reject_band(x_flat[i].unsqueeze(0), sfreq_tensor)
                        #     filtered_x[i] = fx_i
                        #     band_labels.append(band_idx)
                        # band_labels = torch.tensor(band_labels, device=x.device).long()
                        # feats_band = self.model.backbone(filtered_x.view(b, ch, seg, pts))
                        # band_feats = feats_band.mean(dim=1)
                        # band_feats_flat = band_feats.view(b, -1)
                        # band_logits = self.model.band.classifier(band_feats_flat)
                        # loss_band = F.cross_entropy(band_logits, band_labels)
                        # Amp 任务
                        scaled_x = torch.zeros_like(x_flat)
                        amp_labels = []
                        for i in range(b):
                            x_scaled_i, scale_label = self.model.amp.scale_amp(x_flat[i].unsqueeze(0))
                            scaled_x[i] = x_scaled_i
                            amp_labels.append(scale_label)
                        amp_labels = torch.tensor(amp_labels, device=x.device).long()
                        feats_amp = self.model.backbone(scaled_x.view(b, ch, seg, pts))
                        amp_feats = feats_amp.mean(dim=1)
                        amp_feats_flat = amp_feats.view(b, -1)
                        amp_logits = self.model.amp.classifier(amp_feats_flat)
                        loss_amp = F.cross_entropy(amp_logits, amp_labels)
                        # Phase 任务
                        # shifted_x = torch.zeros_like(x_flat)
                        # phase_labels = []
                        # for i in range(b):
                        #     x_shifted_i, phase_label = self.model.phase.phase_shift(x_flat[i].unsqueeze(0))
                        #     shifted_x[i] = x_shifted_i
                        #     phase_labels.append(phase_label)
                        # phase_labels = torch.tensor(phase_labels, device=x.device).long()
                        # feats_phase = self.model.backbone(shifted_x.view(b, ch, seg, pts))
                        # phase_feats = feats_phase.mean(dim=1)
                        # phase_feats_flat = phase_feats.view(b, -1)
                        # phase_logits = self.model.phase.classifier(phase_feats_flat)
                        # loss_phase = F.cross_entropy(phase_logits, phase_labels)
                        # reverse 任务
                        flipped_x = torch.zeros_like(x_flat)      # Placeholder for flipped data
                        reverse_labels = []
                        for i in range(b):
                            # Randomly flip all channels for sample i
                            x_flip_i, flip_label = self.model.reverse.flip_all_or_not(x_flat[i].unsqueeze(0))
                            flipped_x[i] = x_flip_i
                            reverse_labels.append(flip_label)
                        reverse_labels = torch.tensor(reverse_labels, device=x.device).long()
                        # Forward through backbone and reverse classifier
                        feats = self.model.backbone(flipped_x.view(b, ch, seg, pts))
                        reverse_feats = feats.mean(dim=1)                     # average over channel dim
                        reverse_feats_flat = reverse_feats.view(b, -1)
                        reverse_logits = self.model.reverse.classifier(reverse_feats_flat)  # (b, 2)
                        loss_reverse = F.cross_entropy(reverse_logits, reverse_labels)
                        # Combine main task loss and reverse loss
                        # jigsaw 任务
                        x_perm, perm_labels = self.model.jigsaw.make_symmetry(x_flat)   # (B,64,600), (B,)
                        feats_jig = self.model.backbone(x_perm.view(b, ch, seg, pts))  # (B,64,3,200)
                        feats_jig_flat = feats_jig.view(b, -1)                         # (B,64*3*200)
                        loss_jig, _ = self.model.jigsaw.loss_from_features(feats_jig_flat, perm_labels)

                        # 总自监督损失加权求和
                        total_pretext_loss = (self.params.pretext_weight_reverse * loss_reverse +
                                              self.params.pretext_weight_amp * loss_amp +
                                            #   self.params.pretext_weight_phase * loss_phase +
                                              self.params.pretext_weight_jigsaw * loss_jig)
                        loss = total_pretext_loss  # 本步不包含主任务损失
                        alt_flag = False
                    else:
                        # 主任务步：仅计算监督分类损失
                        loss = loss_class
                        alt_flag = True
                else:
                    # 未使用任何自监督任务
                    loss = loss_class

                loss.backward()
                losses.append(loss.data.cpu().numpy())
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)
                    # torch.nn.utils.clip_grad_value_(self.model.parameters(), self.params.clip_value)
                self.optimizer.step()
                self.optimizer_scheduler.step()

            optim_state = self.optimizer.state_dict()

            with torch.no_grad():
                acc, kappa, f1, cm = self.val_eval.get_metrics_for_multiclass(self.model)
                print(
                    "Epoch {} : Training Loss: {:.5f}, acc: {:.5f}, kappa: {:.5f}, f1: {:.5f}, LR: {:.5f}, Time elapsed {:.2f} mins".format(
                        epoch + 1,
                        np.mean(losses),
                        acc,
                        kappa,
                        f1,
                        optim_state['param_groups'][0]['lr'],
                        (timer() - start_time) / 60
                    )
                )
                print(cm)
                if kappa > kappa_best:
                    print("kappa increasing....saving weights !! ")
                    print("Val Evaluation: acc: {:.5f}, kappa: {:.5f}, f1: {:.5f}".format(
                        acc,
                        kappa,
                        f1,
                    ))
                    best_f1_epoch = epoch + 1
                    acc_best = acc
                    kappa_best = kappa
                    f1_best = f1
                    cm_best = cm
                    self.best_model_states = copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(self.best_model_states)
        with torch.no_grad():
            print("***************************Test************************")
            acc, kappa, f1, cm = self.test_eval.get_metrics_for_multiclass(self.model)
            print("***************************Test results************************")
            print(
                "Test Evaluation: acc: {:.5f}, kappa: {:.5f}, f1: {:.5f}".format(
                    acc,
                    kappa,
                    f1,
                )
            )
            print(cm)
            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)
            model_path = self.params.model_dir + "/epoch{}_acc_{:.5f}_kappa_{:.5f}_f1_{:.5f}.pth".format(best_f1_epoch, acc, kappa, f1)
            torch.save(self.model.state_dict(), model_path)
            print("model save in " + model_path)

    def train_for_binaryclass(self):
        acc_best = 0
        roc_auc_best = 0
        pr_auc_best = 0
        cm_best = None
        alt_flag = False  # 用于'all'模式下交替更新
        for epoch in range(self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []
            for x, y in tqdm(self.data_loader['train'], mininterval=10):
                self.optimizer.zero_grad()
                x = x.cuda()
                y = y.cuda()
                pred = self.model(x)

                loss = self.criterion(pred, y)
                # 根据预训练任务配置，计算自监督任务损失
                if self.params.pretext == 'band':
                    b, ch, seg, pts = x.shape
                    x_flat = x.view(b, ch, seg * pts)
                    filtered_x = torch.zeros_like(x_flat)
                    band_labels = []
                    sfreq_tensor = torch.tensor([200], device=x.device)
                    for i in range(b):
                        fx_i, band_idx = self.model.band.reject_band(x_flat[i].unsqueeze(0), sfreq_tensor)
                        filtered_x[i] = fx_i
                        band_labels.append(band_idx)
                    band_labels = torch.tensor(band_labels, device=x.device).long()
                    feats = self.model.backbone(filtered_x.view(b, ch, seg, pts))
                    band_feats = feats.mean(dim=1)
                    band_feats_flat = band_feats.view(b, -1)
                    band_logits = self.model.band.classifier(band_feats_flat)
                    loss_band = F.cross_entropy(band_logits, band_labels)
                    loss = loss_class + self.params.pretext_weight_band * loss_band
                elif self.params.pretext == 'amp':
                    b, ch, seg, pts = x.shape
                    x_flat = x.view(b, ch, seg * pts)
                    scaled_x = torch.zeros_like(x_flat)
                    amp_labels = []
                    for i in range(b):
                        x_scaled_i, scale_label = self.model.amp.scale_amp(x_flat[i].unsqueeze(0))
                        scaled_x[i] = x_scaled_i
                        amp_labels.append(scale_label)
                    amp_labels = torch.tensor(amp_labels, device=x.device).long()
                    feats = self.model.backbone(scaled_x.view(b, ch, seg, pts))
                    amp_feats = feats.mean(dim=1)
                    amp_feats_flat = amp_feats.view(b, -1)
                    amp_logits = self.model.amp.classifier(amp_feats_flat)
                    loss_amp = F.cross_entropy(amp_logits, amp_labels)
                    loss = loss_class + self.params.pretext_weight_amp * loss_amp
                elif self.params.pretext == 'phase':
                    b, ch, seg, pts = x.shape
                    x_flat = x.view(b, ch, seg * pts)
                    shifted_x = torch.zeros_like(x_flat)
                    phase_labels = []
                    for i in range(b):
                        x_shifted_i, phase_label = self.model.phase.phase_shift(x_flat[i].unsqueeze(0))
                        shifted_x[i] = x_shifted_i
                        phase_labels.append(phase_label)
                    phase_labels = torch.tensor(phase_labels, device=x.device).long()
                    feats = self.model.backbone(shifted_x.view(b, ch, seg, pts))
                    phase_feats = feats.mean(dim=1)
                    phase_feats_flat = phase_feats.view(b, -1)
                    phase_logits = self.model.phase.classifier(phase_feats_flat)
                    loss_phase = F.cross_entropy(phase_logits, phase_labels)
                    loss = loss_class + self.params.pretext_weight_phase * loss_phase
                elif self.params.pretext == 'reverse':
                    b, ch, seg, pts = x.shape
                    x_flat = x.view(b, ch, seg * pts)         # Flatten to (b, 64, total_time)
                    flipped_x = torch.zeros_like(x_flat)      # Placeholder for flipped data
                    reverse_labels = []
                    for i in range(b):
                        # Randomly flip all channels for sample i
                        x_flip_i, flip_label = self.model.reverse.flip_all_or_not(x_flat[i].unsqueeze(0))
                        flipped_x[i] = x_flip_i
                        reverse_labels.append(flip_label)
                    reverse_labels = torch.tensor(reverse_labels, device=x.device).long()
                    # Forward through backbone and reverse classifier
                    feats = self.model.backbone(flipped_x.view(b, ch, seg, pts))
                    reverse_feats = feats.mean(dim=1)                     # average over channel dim
                    reverse_feats_flat = reverse_feats.view(b, -1)
                    reverse_logits = self.model.reverse.classifier(reverse_feats_flat)  # (b, 2)
                    loss_reverse = F.cross_entropy(reverse_logits, reverse_labels)
                    # Combine main task loss and reverse loss
                    loss = loss_class + self.params.pretext_weight_reverse * loss_reverse
                elif self.params.pretext == 'jigsaw':
                    x_sym, jig_labels = self.model.jigsaw.make_symmetry(x_flat)             # (B,C,T), (B,)
                    feats_jig = self.model.backbone(x_sym.view(b, ch, seg, pts))            # (B,*,*,*)
                    feats_jig_flat = feats_jig.view(b, -1)                                  # (B,D)
                    loss_jig, _ = self.model.jigsaw.loss_from_features(feats_jig_flat, jig_labels)
                    loss = loss_class + self.params.pretext_weight_jigsaw * loss_jig
                # elif self.params.pretext == 'channel':
                #     b, ch, seg, pts = x.shape
                #     x_flat = x.view(b, ch, seg * pts)         # Flatten to (b, 64, total_time)
                #     inverted_x = torch.zeros_like(x_flat)     # Placeholder for flipped-channel data
                #     channel_labels = []
                #     for i in range(b):
                #         # Randomly invert one channel for sample i
                #         x_inv_i, channel_idx = self.model.channel.invert_channel(x_flat[i].unsqueeze(0))
                #         inverted_x[i] = x_inv_i
                #         channel_labels.append(channel_idx)
                #     channel_labels = torch.tensor(channel_labels, device=x.device).long()
                #     # Forward through backbone and channel classifier
                #     feats = self.model.backbone(inverted_x.view(b, ch, seg, pts))
                #     channel_feats = feats.mean(dim=1)                     # average over channel dim
                #     channel_feats_flat = channel_feats.view(b, -1)
                #     channel_logits = self.model.channel.classifier(channel_feats_flat)  # (b, 64)
                #     loss_channel = F.cross_entropy(channel_logits, channel_labels)
                #     # Combine main task loss and channel loss
                #     loss = loss_class + self.params.pretext_weight_channel * loss_channel
                elif self.params.pretext == 'all':
                    if alt_flag:
                        b, ch, seg, pts = x.shape
                        x_flat = x.view(b, ch, seg * pts)
                        filtered_x = torch.zeros_like(x_flat)
                        band_labels = []
                        sfreq_tensor = torch.tensor([200], device=x.device)
                        for i in range(b):
                            fx_i, band_idx = self.model.band.reject_band(x_flat[i].unsqueeze(0), sfreq_tensor)
                            filtered_x[i] = fx_i
                            band_labels.append(band_idx)
                        band_labels = torch.tensor(band_labels, device=x.device).long()
                        feats_band = self.model.backbone(filtered_x.view(b, ch, seg, pts))
                        band_feats = feats_band.mean(dim=1)
                        band_feats_flat = band_feats.view(b, -1)
                        band_logits = self.model.band.classifier(band_feats_flat)
                        loss_band = F.cross_entropy(band_logits, band_labels)
                        scaled_x = torch.zeros_like(x_flat)
                        amp_labels = []
                        for i in range(b):
                            x_scaled_i, scale_label = self.model.amp.scale_amp(x_flat[i].unsqueeze(0))
                            scaled_x[i] = x_scaled_i
                            amp_labels.append(scale_label)
                        amp_labels = torch.tensor(amp_labels, device=x.device).long()
                        feats_amp = self.model.backbone(scaled_x.view(b, ch, seg, pts))
                        amp_feats = feats_amp.mean(dim=1)
                        amp_feats_flat = amp_feats.view(b, -1)
                        amp_logits = self.model.amp.classifier(amp_feats_flat)
                        loss_amp = F.cross_entropy(amp_logits, amp_labels)

                        total_pretext_loss = (self.params.pretext_weight_reverse * loss_reverse +
                                              self.params.pretext_weight_amp * loss_amp +
                                              self.params.pretext_weight_phase * loss_phase
                                              )
                        loss = total_pretext_loss
                        alt_flag = False
                    else:
                        loss = loss_class
                        alt_flag = True
                else:
                    loss = loss_class
                    
                loss.backward()
                losses.append(loss.data.cpu().numpy())
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)
                    # torch.nn.utils.clip_grad_value_(self.model.parameters(), self.params.clip_value)
                self.optimizer.step()
                self.optimizer_scheduler.step()

            optim_state = self.optimizer.state_dict()

            with torch.no_grad():
                acc, pr_auc, roc_auc, cm = self.val_eval.get_metrics_for_binaryclass(self.model)
                print(
                    "Epoch {} : Training Loss: {:.5f}, acc: {:.5f}, pr_auc: {:.5f}, roc_auc: {:.5f}, LR: {:.5f}, Time elapsed {:.2f} mins".format(
                        epoch + 1,
                        np.mean(losses),
                        acc,
                        pr_auc,
                        roc_auc,
                        optim_state['param_groups'][0]['lr'],
                        (timer() - start_time) / 60
                    )
                )
                print(cm)
                if roc_auc > roc_auc_best:
                    print("roc_auc increasing....saving weights !! ")
                    print("Val Evaluation: acc: {:.5f}, pr_auc: {:.5f}, roc_auc: {:.5f}".format(
                        acc,
                        pr_auc,
                        roc_auc,
                    ))
                    best_f1_epoch = epoch + 1
                    acc_best = acc
                    pr_auc_best = pr_auc
                    roc_auc_best = roc_auc
                    cm_best = cm
                    self.best_model_states = copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(self.best_model_states)
        with torch.no_grad():
            print("***************************Test************************")
            acc, pr_auc, roc_auc, cm = self.test_eval.get_metrics_for_binaryclass(self.model)
            print("***************************Test results************************")
            print(
                "Test Evaluation: acc: {:.5f}, pr_auc: {:.5f}, roc_auc: {:.5f}".format(
                    acc,
                    pr_auc,
                    roc_auc,
                )
            )
            print(cm)
            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)
            model_path = self.params.model_dir + "/epoch{}_acc_{:.5f}_pr_{:.5f}_roc_{:.5f}.pth".format(best_f1_epoch, acc, pr_auc, roc_auc)
            torch.save(self.model.state_dict(), model_path)
            print("model save in " + model_path)

    def train_for_regression(self):
        corrcoef_best = 0
        r2_best = 0
        rmse_best = 0
        for epoch in range(self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []
            for x, y in tqdm(self.data_loader['train'], mininterval=10):
                self.optimizer.zero_grad()
                x = x.cuda()
                y = y.cuda()
                pred = self.model(x)
                loss = self.criterion(pred, y)

                loss.backward()
                losses.append(loss.data.cpu().numpy())
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)
                    # torch.nn.utils.clip_grad_value_(self.model.parameters(), self.params.clip_value)
                self.optimizer.step()
                self.optimizer_scheduler.step()

            optim_state = self.optimizer.state_dict()

            with torch.no_grad():
                corrcoef, r2, rmse = self.val_eval.get_metrics_for_regression(self.model)
                print(
                    "Epoch {} : Training Loss: {:.5f}, corrcoef: {:.5f}, r2: {:.5f}, rmse: {:.5f}, LR: {:.5f}, Time elapsed {:.2f} mins".format(
                        epoch + 1,
                        np.mean(losses),
                        corrcoef,
                        r2,
                        rmse,
                        optim_state['param_groups'][0]['lr'],
                        (timer() - start_time) / 60
                    )
                )
                if r2 > r2_best:
                    print("r2 increasing....saving weights !! ")
                    print("Val Evaluation: corrcoef: {:.5f}, r2: {:.5f}, rmse: {:.5f}".format(
                        corrcoef,
                        r2,
                        rmse,
                    ))
                    best_r2_epoch = epoch + 1
                    corrcoef_best = corrcoef
                    r2_best = r2
                    rmse_best = rmse
                    self.best_model_states = copy.deepcopy(self.model.state_dict())

        self.model.load_state_dict(self.best_model_states)
        with torch.no_grad():
            print("***************************Test************************")
            corrcoef, r2, rmse = self.test_eval.get_metrics_for_regression(self.model)
            print("***************************Test results************************")
            print(
                "Test Evaluation: corrcoef: {:.5f}, r2: {:.5f}, rmse: {:.5f}".format(
                    corrcoef,
                    r2,
                    rmse,
                )
            )

            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)
            model_path = self.params.model_dir + "/epoch{}_corrcoef_{:.5f}_r2_{:.5f}_rmse_{:.5f}.pth".format(best_r2_epoch, corrcoef, r2, rmse)
            torch.save(self.model.state_dict(), model_path)
            print("model save in " + model_path)