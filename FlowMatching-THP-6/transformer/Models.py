import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import transformer.Constants as Constants
from transformer.Layers import Encoder, get_non_pad_mask
from flow_matching.path import ConditionalFlowMatcher
from flow_matching.loss import FlowMatchingLoss


# --- 1. GMM 原型分类头 (结构化潜空间核心) ---
class GMMClassifierHead(nn.Module):
    """
    基于距离的分类头 (Distance-based Classifier).
    不使用 Dot-Product (w*x+b)，而是计算 ||z - mu_k||^2。
    这迫使潜空间形成以 mu_k 为中心的聚类结构 (GMM)。
    """

    def __init__(self, d_model, num_types):
        super().__init__()
        self.d_model = d_model
        self.num_types = num_types

        # 可学习的聚类中心 (Prototypes)
        # 初始化为正态分布，代表每一类在潜空间的理想位置
        self.centers = nn.Parameter(torch.randn(num_types, d_model))

    def forward(self, z):
        # z: (B, L, D) - 历史上下文
        # centers: (K, D)

        B, L, D = z.shape
        z_flat = z.reshape(-1, D)

        # 计算欧氏距离矩阵 (B*L, K)
        # squared Euclidean distance
        dists = torch.cdist(z_flat, self.centers, p=2).pow(2)

        # Logits = -0.5 * dists (距离越小，概率越大)
        # 这等价于高斯分布的对数似然 (忽略常数项)
        logits = -0.5 * dists

        return logits.view(B, L, self.num_types)


# --- 2. AdaIN 残差块 (保持不变) ---
class AdaINBlock(nn.Module):
    def __init__(self, d_hid, d_cond):
        super().__init__()
        self.norm = nn.GroupNorm(8, d_hid)
        self.linear1 = nn.Linear(d_hid, d_hid)
        self.linear2 = nn.Linear(d_hid, d_hid)
        self.act = nn.GELU()
        self.scale_shift_gen = nn.Sequential(
            nn.GELU(),
            nn.Linear(d_cond, 2 * d_hid)
        )

    def forward(self, x, c):
        residual = x
        h = self.norm(x)
        c_perm = c.permute(0, 2, 1)
        scale_shift = self.scale_shift_gen(c_perm.transpose(1, 2)).transpose(1, 2)
        scale, shift = torch.chunk(scale_shift, 2, dim=1)
        h = h * (1 + scale) + shift
        h = h.permute(0, 2, 1)
        h = self.act(self.linear1(h))
        h = self.linear2(h)
        h = h.permute(0, 2, 1)
        return residual + h


# --- 3. 向量场网络 (Vector Field) ---
class VectorField_Optimized(nn.Module):
    def __init__(self, d_in, d_cond, d_hid, d_out, num_blocks=4):
        super().__init__()
        self.t_embed_layer = nn.Sequential(
            nn.Linear(1, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, d_hid)
        )
        # Input: x (Time) + t_embed
        self.initial_mapping = nn.Linear(d_in + d_hid, d_hid)
        self.blocks = nn.ModuleList([
            AdaINBlock(d_hid, d_cond) for _ in range(num_blocks)
        ])
        self.final_output = nn.Linear(d_hid, d_out)

    def forward(self, x, t, c):
        # x: (B, L, 1), t: (B, L, 1), c: (B, L, D_cond)
        t_embed = self.t_embed_layer(t)
        x_input = torch.cat([x, t_embed], dim=-1)
        h = self.initial_mapping(x_input)
        h = h.permute(0, 2, 1)  # Channel-First
        for block in self.blocks:
            h = block(h, c)
        h = h.permute(0, 2, 1)  # Channel-Last
        out = self.final_output(h)
        return out


# --- 4. SOTA 级 Flow Matching 模型 (Advanced) ---
class FlowMatchingTHP(nn.Module):

    def __init__(self, num_types, config):
        super().__init__()
        self.config = config
        self.num_types = num_types
        self.normalize = config.normalize

        # 1. 历史编码器
        self.encoder = Encoder(
            num_types=num_types,
            d_model=config.d_model,
            d_inner=config.d_inner_hid,
            n_layers=config.n_layers,
            n_head=config.n_head,
            d_k=config.d_k,
            d_v=config.d_v,
            dropout=config.dropout,
        )

        # 2. 【升级】GMM 分类头 (Structured Latent Space)
        self.type_predictor = GMMClassifierHead(config.d_model, num_types)
        self.type_loss_func = nn.CrossEntropyLoss(ignore_index=-1)

        # 3. 【升级】类型-历史融合层 (Type Conditioning)
        # 将 History (d_model) 和 Target Type Embedding (d_model) 融合
        self.type_fusion = nn.Sequential(
            nn.Linear(config.d_model * 2, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout)
        )

        # 4. 时间生成流
        self.x_dim = 1
        self.v_field = VectorField_Optimized(
            d_in=self.x_dim,
            d_cond=config.d_model,  # 融合后的 context 维度
            d_hid=config.d_inner_hid,
            d_out=self.x_dim,
            num_blocks=4
        )

        self.flow_matcher = ConditionalFlowMatcher(sigma=config.fm_sigma)
        self.fm_loss_func = FlowMatchingLoss()

        # Stats containers
        self.mean_log_data = 0.0
        self.var_log_data = 1.0
        self.mean_data = 1.0

    def forward(self, event_type, event_time, time_gap_norm):
        """
        Training Forward Pass
        这里我们使用 Teacher Forcing: 用真实的下一个事件类型来指导时间生成
        """
        non_pad_mask = get_non_pad_mask(event_type)

        # 1. Encode History -> c
        enc_output = self.encoder(event_type, event_time, non_pad_mask)
        c = enc_output[:, :-1, :]  # (B, L-1, D)

        # 2. Predict Type (P(k|h))
        type_logits = self.type_predictor(c)

        # 3. Prepare Flow Condition (P(t|h, k))
        # 获取 Ground Truth Next Type (Teacher Forcing)
        # event_type: [e1, e2, e3, ...]
        # target_type_idx: [e2, e3, ...]
        target_type_idx = event_type[:, 1:]

        # 重用 Encoder 的 Embedding 层来获取 Type Embedding
        # 注意处理 Padding (0) 的情况，虽然 mask 会盖住，但 embedding 不能报错
        target_type_emb = self.encoder.event_type_emb(target_type_idx)

        # 融合：将“历史”和“目标类型”结合
        c_cond = self.type_fusion(torch.cat([c, target_type_emb], dim=-1))

        # 4. Flow Matching
        # x_1 = Target Time
        x_1 = time_gap_norm.unsqueeze(-1)  # (B, L-1, 1)
        x_0 = torch.randn_like(x_1)
        t = torch.rand(x_1.shape[0], x_1.shape[1], 1, device=x_1.device)

        x_t, u_t = self.flow_matcher.sample_conditional_path(x_0, x_1, t)

        # 注意：传入的是融合了类型信息的 c_cond
        v_pred = self.v_field(x_t, t, c_cond)

        prediction = {
            'v_pred': v_pred,
            'u_t': u_t,
            'type_logits': type_logits
        }

        return enc_output, prediction

    def compute_loss_diagnostic(self, prediction, event_type):
        v_pred = prediction['v_pred']
        u_t = prediction['u_t']
        type_logits = prediction['type_logits']

        target_type = event_type[:, 1:]
        mask = (target_type != Constants.PAD)

        # 1. Time Loss
        mask_fm = mask.unsqueeze(-1).float()
        fm_loss = self.fm_loss_func(v_pred, u_t, mask_fm)

        # 2. Type Loss
        target_labels = target_type - 1
        target_labels[~mask] = -1

        type_loss = self.type_loss_func(
            type_logits.reshape(-1, self.num_types),
            target_labels.reshape(-1)
        )

        # 3. (Optional) GMM Center Regularization
        # 可以加一个正则项，让不同类的 Center 尽量远离，防止坍塌
        # 但 CrossEntropy 通常已经隐含了这个要求

        total_loss = fm_loss + self.config.loss_lambda * type_loss

        return total_loss, fm_loss.item(), type_loss.item()

    def denormalize_time(self, time_norm):
        if self.normalize == 'log':
            return torch.exp(time_norm * self.var_log_data + self.mean_log_data)
        elif self.normalize == 'normal':
            return time_norm * self.mean_data
        else:
            return time_norm