# 左右半球通道对称交换（中线不动）→ 二分类：是否交换
from __future__ import annotations
from typing import List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

# —— 你这份 64 通道（0-based）左右成对 & 中线 —— #
DEFAULT_PAIRS_64: List[Tuple[int, int]] = [
    (0,1),    # Fp1↔Fp2
    (2,6), (3,5),                     # F7↔F8, F3↔F4
    (7,10), (8,9),                    # FC5↔FC6, FC1↔FC2
    (11,15), (12,14),                 # T7↔T8, C3↔C4
    (16,21), (17,20), (18,19),        # TP9↔TP10, CP5↔CP6, CP1↔CP2
    (22,26), (23,25),                 # P7↔P8, P3↔P4
    (27,31), (28,30),                 # PO9↔PO10, O1↔O2
    (32,35), (33,34),                 # AF7↔AF8, AF3↔AF4
    (36,39), (37,38),                 # F5↔F6, F1↔F2
    (40,45), (41,44),                 # FT9↔FT10, FT7↔FT8
    (42,43),                          # FC3↔FC4
    (46,49), (47,48),                 # C5↔C6, C1↔C2
    (50,54), (51,53),                 # TP7↔TP8, CP3↔CP4
    (55,58), (56,57),                 # P5↔P6, P1↔P2
    (59,63), (60,62),                 # PO7↔PO8, PO3↔PO4
]
DEFAULT_MIDLINE_64 = [4, 13, 24, 29, 52, 61]  # Fz, Cz, Pz, Oz, CPz, POz

class JigsawPretext(nn.Module):
    """
    使用方法：
      x: (B, C, seg, pts)  -> 在外部展平到 (B, C, T) 传给 make_symmetry()
      然后 backbone 得到特征 feats (B, ...)，展平为 feats_flat (B, D)，
      调用 loss_from_features(feats_flat, labels) 得到 CE 损失。
    """
    def __init__(self,
                 pairs: Optional[List[Tuple[int,int]]] = None,
                 midline: Optional[List[int]] = None,
                 hidden_dim: int = 1024):
        super().__init__()
        self.pairs = pairs if pairs is not None else DEFAULT_PAIRS_64
        self.midline = set(midline if midline is not None else DEFAULT_MIDLINE_64)
        self.hidden_dim = hidden_dim
        # 惰性构建分类器：首见输入维度时再建
        self.classifier: Optional[nn.Sequential] = None
        self._in_dim: Optional[int] = None

    @torch.no_grad()
    def make_symmetry(self, x_flat: torch.Tensor):
        """
        输入  x_flat: (B, C, T)
        输出  x_out:  (B, C, T) ；labels: (B,) 0=未交换, 1=已交换
        仅对左右成对通道互换；midline 不动。
        """
        B, C, T = x_flat.shape
        out = x_flat.clone()
        labels = torch.zeros(B, dtype=torch.long, device=x_flat.device)
        # 越界保护：只保留有效对
        pairs = [(i,j) for (i,j) in self.pairs if i < C and j < C]
        for b in range(B):
            do_swap = torch.randint(0, 2, (1,), device=x_flat.device).item()  # 0/1
            if do_swap == 1:
                for i, j in pairs:
                    if (i in self.midline) or (j in self.midline):
                        continue
                    tmp = out[b, i].clone()
                    out[b, i] = out[b, j]
                    out[b, j] = tmp
                labels[b] = 1
        return out, labels

    def _ensure_head(self, in_dim: int, device: Optional[torch.device] = None):
        """
        惰性创建/重建分类头；把模块放到指定 device（默认放到当前可见 device）
        """
        need_rebuild = (self.classifier is None) or (self._in_dim != in_dim)
        if need_rebuild:
            self.classifier = nn.Sequential(
                nn.Linear(in_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(self.hidden_dim, 256),
                nn.GELU(),
                nn.Linear(256, 2),  # 是否交换
            )
            self._in_dim = in_dim
        if device is not None:
            self.classifier.to(device)

    def loss_from_features(self, feats_flat: torch.Tensor, swap_labels: torch.Tensor):
        """
        feats_flat: (B, D) 由 backbone 输出展平
        swap_labels: (B,) in {0,1}
        """
        self._ensure_head(feats_flat.size(1), feats_flat.device)  # 放到相同 device
        logits = self.classifier(feats_flat)
        loss = F.cross_entropy(logits, swap_labels.to(feats_flat.device))
        preds = logits.argmax(dim=-1)
        return loss, preds

