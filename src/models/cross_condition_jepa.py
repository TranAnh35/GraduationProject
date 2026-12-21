"""JEPA cặp-điều-kiện cho đường rebuild (docs/DESIGN.md mục 4-5).

Luồng: patch A (condition nguồn) -> wedge context -> encoder; patch B
(condition đích, cùng toạ độ vật lý) -> wedge bù -> target encoder (EMA
hoặc stop-grad). Predictor đọc latent context của A và vị trí target để dự
đoán latent của B. Không có condition token, không có metadata.

Loss = `pred_loss` (normalized-L1 theo probe, mặc định) + VICReg trên latent
context đã center theo scan khi `use_vicreg`. Mọi regularizer/head thử
nghiệm trước đây (SIGReg, L_suff, CARE, Barlow-Twins xuyên condition) đã
bị xoá ngày 2026-12-17 cùng các arm sinh ra chúng; chẩn đoán sụp đổ biểu
diễn hiện tại dựa trên hai thành phần này (`docs/JOURNAL.md`).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..configs.config import CrossConditionConfig
from ..data.topologies import get_contiguous_star_masks
from .context_encoder import ContextEncoder
from .predictor import CrossConditionPredictor
from .target_encoder import TargetEncoder
from .tokenizer import LocalContrastTokenizer


def normalized_probe_l1(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """L1 sau khi z-score mỗi probe theo chiều feature.

    Bất biến với phép co giãn theo probe của latent nên thu nhỏ latent không
    giảm được loss; dự đoán hằng số vẫn bị phạt. Tính bằng float32 để tránh
    inf/NaN dưới AMP (std fp16 quá nhỏ so với clamp).
    """
    pred_f, tgt_f = pred.float(), tgt.float()
    h_pred = (pred_f - pred_f.mean(-1, keepdim=True)) / pred_f.std(-1, keepdim=True).clamp_min(1e-6)
    h_tgt = (tgt_f - tgt_f.mean(-1, keepdim=True)) / tgt_f.std(-1, keepdim=True).clamp_min(1e-6)
    return (h_pred - h_tgt).abs().mean(dim=(-2, -1)).mean()


def center_by_group(z_f: torch.Tensor, group_id: Optional[torch.Tensor] = None,
                    min_group_size: int = 2) -> torch.Tensor:
    """Trừ mean theo nhóm (scan); nhóm nhỏ hơn `min_group_size` rơi về mean toàn cục."""
    z_f = z_f.float()
    if group_id is None:
        return z_f - z_f.mean(dim=0, keepdim=True)
    uniq, inv = torch.unique(group_id, return_inverse=True)
    counts = torch.bincount(inv, minlength=uniq.numel())
    sums = torch.zeros(uniq.numel(), z_f.shape[1], device=z_f.device, dtype=torch.float32)
    sums.index_add_(0, inv, z_f)
    means = sums / counts.clamp_min(1).unsqueeze(1).float()
    m = means[inv]
    small = counts[inv] < int(min_group_size)
    return torch.where(small.unsqueeze(1), z_f - z_f.mean(dim=0, keepdim=True), z_f - m)


def compute_vicreg_loss(z: torch.Tensor, var_weight: float = 1.0, cov_weight: float = 1.0,
                        gamma: float = 1.0, eps: float = 1e-4,
                        scan_id: Optional[torch.Tensor] = None,
                        min_group_size: int = 2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """VICReg trên latent đã center theo scan."""
    z_f = z.float()
    z_cent = center_by_group(z_f, scan_id, min_group_size=min_group_size)
    std = torch.sqrt(z_cent.var(dim=0, unbiased=False) + eps)
    var_loss = torch.mean(F.relu(gamma - std))
    n = z_cent.shape[0]
    cov = (z_cent.T @ z_cent) / max(n - 1, 1)
    cov_off = cov - torch.diag(torch.diag(cov))
    cov_loss = (cov_off ** 2).sum() / z_f.shape[1]
    return var_weight * var_loss + cov_weight * cov_loss, var_loss, cov_loss


def compute_patch_probe_vicreg(h_ctx: torch.Tensor, var_weight: float = 1.0,
                               cov_weight: float = 1.0, gamma: float = 1.0,
                               eps: float = 1e-4
                               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """VICReg trong phạm vi một patch: variance/covariance GIỮA các probe context.

    `h_ctx`: [B, N_ctx, D]. Khác `compute_vicreg_loss` (quần thể = cả batch đã
    center theo scan, đo đa dạng giữa các patch) — hàm này đo đa dạng giữa
    N_ctx probe của cùng patch, đúng chỗ collapse trong-patch xảy ra (smoke
    2026-12-17: without VICReg std giữa probe ~0.001). Không cần center theo
    scan vì phương sai trong patch bất biến với hằng số chung của scan.
    Trả (vic, var_loss, cov_loss) trung bình trên batch, cùng convention.
    """
    z = h_ctx.float()                                # [B, N, D]
    B, N, D = z.shape
    std = z.std(dim=1, unbiased=False)               # [B, D]
    var_loss = torch.mean(F.relu(gamma - std))
    zc = z - z.mean(dim=1, keepdim=True)
    cov = torch.bmm(zc.transpose(1, 2), zc) / max(N - 1, 1)   # [B, D, D]
    cov_off = cov - torch.diag_embed(torch.diagonal(cov, dim1=1, dim2=2))
    cov_loss = ((cov_off ** 2).sum(dim=(1, 2)) / D).mean()
    vic = var_weight * var_loss + cov_weight * cov_loss
    return vic, var_loss, cov_loss


class CrossConditionJEPA(nn.Module):
    def __init__(self, config: Optional[CrossConditionConfig] = None):
        super().__init__()
        if config is None:
            config = CrossConditionConfig()
        self.config = config
        self.tokenizer = LocalContrastTokenizer(config)
        self.context_encoder = ContextEncoder(config)
        self.target_encoder = TargetEncoder(config)
        self._init_target_encoder()
        self.predictor = CrossConditionPredictor(config)
        # Aux decode head: latent context probe -> 3 dai luong vat ly
        # (log_amp_rel_bg, log_resid_energy, log_peak_rel_bg). Chi dung khi
        # config.aux_decode_weight > 0.
        self.aux_head = (nn.Linear(config.embed_dim, 3)
                         if config.aux_decode_weight > 0 else None)

        tgt_bank, ctx_bank = get_contiguous_star_masks(
            star_radii=tuple(config.star_radii),
            num_target_rays=int(config.num_target_rays),
        )
        self.register_buffer("target_idx_bank", torch.from_numpy(tgt_bank).long(), persistent=False)
        self.register_buffer("context_idx_bank", torch.from_numpy(ctx_bank).long(), persistent=False)

    def _init_target_encoder(self):
        for p_tgt, p_ctx in zip(self.target_encoder.encoder.parameters(),
                                self.context_encoder.parameters()):
            p_tgt.data.copy_(p_ctx.data)
            p_tgt.requires_grad = False

    def update_target_encoder(self, momentum: float = 0.996):
        if self.config.use_ema_target:
            self.target_encoder.update_ema(self.context_encoder, momentum=momentum)

    @staticmethod
    def _probe_physical_targets(x: torch.Tensor) -> torch.Tensor:
        """3 dai luong vat ly per-probe tu patch tho [B,5,5,C] -> [B,25,3].

        Giong probe_physical_targets trong experiments/drivers/eval_latent.py
        (log_amp_rel_bg, log_resid_energy, log_peak_rel_bg).
        """
        B = x.shape[0]
        xf = x.reshape(B, 25, -1).double()
        b = xf.median(dim=1, keepdim=True).values
        ptp_b = (b.amax(-1) - b.amin(-1)).clamp_min(1e-6)
        ptp_p = (xf.amax(-1) - xf.amin(-1)).clamp_min(1e-6)
        log_amp = torch.log(ptp_p / ptp_b + 1e-6)
        resid_e = ((xf - b) ** 2).mean(-1) / (b ** 2).mean(-1).clamp_min(1e-6)
        log_resid = torch.log(resid_e + 1e-6)
        log_peak = torch.log(xf.abs().amax(-1) / ptp_b + 1e-6)
        return torch.stack([log_amp, log_resid, log_peak], dim=-1).float()

    @staticmethod
    def _scan_centered(y: torch.Tensor, scan_id: torch.Tensor) -> torch.Tensor:
        """y [B,P,K] -> y - mean(y | scan_id) theo probe-pos, trong batch.

        scan_id = file A cua sample (dieu kien do); mean tinh tren cac
        sample cung file trong batch -> residual = pattern khong gian.
        """
        out = y.clone()
        for s in torch.unique(scan_id):
            m = scan_id == s
            if int(m.sum()) >= 2:
                out[m] = y[m] - y[m].mean(dim=0, keepdim=True)
            # singleton: giu raw (residual=0 se day aux head ve 0 sai)
        return out

    def _encode_target(self, tokens, pos):
        if self.config.use_ema_target:
            return self.target_encoder(tokens, pos)
        return self.context_encoder(tokens, pos)

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor,
                scan_id: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        cfg = self.config
        B, device = x_a.shape[0], x_a.device

        tokens_a, pos_a = self.tokenizer(x_a)
        tokens_b, pos_b = self.tokenizer(x_b)

        batch_arange = torch.arange(B, device=device).unsqueeze(1)
        num_masks = self.target_idx_bank.shape[0]
        if self.training:
            mask_sel = torch.randint(0, num_masks, (B,), device=device)
        else:
            mask_sel = torch.arange(B, device=device) % num_masks
        ctx_idx = self.context_idx_bank[mask_sel]   # [B, 16]
        tgt_idx = self.target_idx_bank[mask_sel]    # [B, 9]

        ctx_tokens_a = tokens_a[batch_arange, ctx_idx]
        ctx_pos_a = pos_a[batch_arange, ctx_idx]
        tgt_tokens_b = tokens_b[batch_arange, tgt_idx]
        tgt_pos_b = pos_b[batch_arange, tgt_idx]

        H_ctx_a = self.context_encoder(ctx_tokens_a, ctx_pos_a)
        with torch.no_grad():
            H_tgt_b = self._encode_target(tgt_tokens_b, tgt_pos_b)

        H_pred_b = self.predictor(H_ctx_a, tgt_pos_b)
        if cfg.pred_loss_type == "normalized_l1":
            pred_loss = normalized_probe_l1(H_pred_b, H_tgt_b)
        else:
            pred_loss = F.l1_loss(H_pred_b.float(), H_tgt_b.float())

        zero = torch.tensor(0.0, device=device)
        var_loss = cov_loss = vicreg_loss = zero

        if cfg.use_vicreg and (cfg.var_weight > 0 or cfg.cov_weight > 0):
            # Nhánh 1: đa dạng GIỮA các probe trong cùng patch (chống collapse
            # trong-patch — quần thể đúng là N_ctx probe của từng patch).
            vic_probe, var_p, cov_p = compute_patch_probe_vicreg(
                H_ctx_a, var_weight=cfg.var_weight, cov_weight=cfg.cov_weight,
                gamma=cfg.var_gamma)
            # Nhánh 2: đa dạng latent patch-mean GIỮA các scan trong batch
            # (center theo scan để không thưởng cho khác biệt condition).
            patch_ctx = H_ctx_a.mean(dim=1)
            vic_patch, var_t, cov_t = compute_vicreg_loss(
                patch_ctx, var_weight=cfg.var_weight, cov_weight=cfg.cov_weight,
                gamma=cfg.var_gamma,
                scan_id=scan_id if cfg.scan_centered_vicreg else None, min_group_size=2)
            vicreg_loss = 0.5 * (vic_probe + vic_patch)
            var_loss, cov_loss = 0.5 * (var_p + var_t), 0.5 * (cov_p + cov_t)

        aux_loss = zero
        if self.aux_head is not None:
            phys = self._probe_physical_targets(x_a)          # [B,25,3]
            if scan_id is not None:
                # residual theo file (condition): buoc head phai predict
                # pattern khong gian bat bien-condition thay vi muc
                # condition-level (aux v1 raw target chi giu duoc
                # condition-correlated amplitude -> resid R2 khong doi).
                phys = self._scan_centered(phys, scan_id)
            phys_ctx = phys[batch_arange, ctx_idx]            # [B,16,3]
            aux_pred = self.aux_head(H_ctx_a.float())         # [B,16,3]
            # per-channel loss roi trong so hoa: kenh defect-sensitive
            # (log_resid_energy, idx 1) co the duoc nhan qua
            # config.aux_channel_weights ma khong doi head.
            ch_loss = F.smooth_l1_loss(aux_pred, phys_ctx,
                                      reduction="none").mean(dim=(0, 1))
            w = torch.tensor(cfg.aux_channel_weights, device=device,
                             dtype=ch_loss.dtype)
            aux_loss = (ch_loss * w).sum() / w.sum().clamp_min(1e-8)

        total_loss = pred_loss + vicreg_loss + cfg.aux_decode_weight * aux_loss
        return {
            "total_loss": total_loss,
            "pred_loss": pred_loss,
            "var_loss": var_loss,
            "cov_loss": cov_loss,
            "vicreg_loss": vicreg_loss,
            "aux_loss": aux_loss,
            "H_ctx_a": H_ctx_a,
            "H_tgt_b": H_tgt_b,
            "H_pred_b": H_pred_b,
        }

    def encode_all(self, x: torch.Tensor) -> torch.Tensor:
        """Latent mọi probe [B, 25, D] của một patch (context encoder)."""
        tokens, pos = self.tokenizer(x)
        return self.context_encoder(tokens, pos)

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Dense feature downstream: [h_center, h_center - mean(h_ring24)] -> [B, 128]."""
        h_all = self.encode_all(x)
        h_center = h_all[:, 0, :]
        h_ring = h_all[:, 1:, :].mean(dim=1)
        return torch.cat([h_center, h_center - h_ring], dim=-1)
