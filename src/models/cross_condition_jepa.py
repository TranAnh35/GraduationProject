"""JEPA cặp-điều-kiện cho đường rebuild (PLAN.md mục 4-5).

Luồng: patch A (condition nguồn) -> wedge context -> encoder; patch B (condition
đích, cùng toạ độ vật lý) -> wedge bù -> target encoder (EMA hoặc stop-grad).
Predictor đọc latent context của A và vị trí target để dự đoán latent của B.
Không có condition token, không có metadata, không có `ref_*` nào được đọc:
điều kiện đã đo được trong nền cục bộ của token (PLAN.md D1-D3).

Loss = `L_align` (normalized L1 theo probe trên latent target) + regularizer
theo arm (VICReg | SIGReg | không) + `λ_suff * L_suff` + `care_weight * CARE`.
`control` thay latent target bằng hằng số theo batch (`const`, C-const) hoặc
hoán vị batch (`shuf`, C-shuf) để kiểm tra alignment có mang thông tin không.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ..configs.config import CrossConditionConfig
    from ..data.topologies import get_contiguous_star_masks
except ImportError:  # Allow legacy top-level ``models.cross_condition_jepa`` imports.
    from configs.config import CrossConditionConfig
    from data.topologies import get_contiguous_star_masks

from .context_encoder import ContextEncoder
from .predictor import CrossConditionPredictor
from .target_encoder import TargetEncoder
from .tokenizer import LocalContrastTokenizer


def normalized_probe_l1(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """L1 sau khi z-score mỗi probe theo chiều feature (giữ từ bản cũ).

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
    """Trừ mean theo nhóm (scan); nhóm nhỏ hơn `min_group_size` rơi về mean toàn cục.

    Ngăn một cửa sổ đơn lẻ tự thoả mãn VICReg bằng cách giữ mean của chính nó.
    """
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
    """VICReg trên latent đã center theo scan (giữ nguyên định nghĩa cũ)."""
    z_f = z.float()
    z_cent = center_by_group(z_f, scan_id, min_group_size=min_group_size)
    std = torch.sqrt(z_cent.var(dim=0, unbiased=False) + eps)
    var_loss = torch.mean(F.relu(gamma - std))
    n = z_cent.shape[0]
    cov = (z_cent.T @ z_cent) / max(n - 1, 1)
    cov_off = cov - torch.diag(torch.diag(cov))
    cov_loss = (cov_off ** 2).sum() / z_f.shape[1]
    return var_weight * var_loss + cov_weight * cov_loss, var_loss, cov_loss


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
        # Head phụ của L_suff và CARE-PECT: luôn tồn tại (checkpoint có hình
        # dạng cố định giữa các arm), chỉ được tính loss khi trọng số > 0.
        D = int(config.embed_dim)
        self.suff_head = nn.Linear(D, 1)
        self.care_head = nn.Linear(D, 1)

        tgt_bank, ctx_bank = get_contiguous_star_masks(
            star_radii=tuple(getattr(config, "star_radii", (2, 4, 7))),
            num_target_rays=int(getattr(config, "num_target_rays", 3)),
        )
        self.register_buffer("target_idx_bank", torch.from_numpy(tgt_bank).long(), persistent=False)
        self.register_buffer("context_idx_bank", torch.from_numpy(ctx_bank).long(), persistent=False)

    def _init_target_encoder(self):
        for p_tgt, p_ctx in zip(self.target_encoder.encoder.parameters(),
                                self.context_encoder.parameters()):
            p_tgt.data.copy_(p_ctx.data)
            p_tgt.requires_grad = False

    def update_target_encoder(self, momentum: float = 0.996):
        if getattr(self.config, "use_ema_target", True):
            self.target_encoder.update_ema(self.context_encoder, momentum=momentum)

    def _encode_target(self, tokens, pos):
        if getattr(self.config, "use_ema_target", True):
            return self.target_encoder(tokens, pos)
        return self.context_encoder(tokens, pos)

    def _sigreg_loss(self, z: torch.Tensor) -> torch.Tensor:
        """SIGReg sketched: ép phân phối chiếu ngẫu nhiên về Gaussian đẳng hướng."""
        num_slices = int(getattr(self.config, "sigreg_num_slices", 256))
        t_max = float(getattr(self.config, "sigreg_t_max", 3.0))
        t_steps = int(getattr(self.config, "sigreg_t_steps", 17))
        w = F.normalize(torch.randn(num_slices, z.shape[-1], device=z.device, dtype=z.dtype), dim=-1)
        proj = z @ w.t()
        ts = torch.linspace(0.0, t_max, t_steps, device=z.device, dtype=z.dtype)
        target = torch.exp(-0.5 * ts * ts)
        loss = proj.new_zeros(())
        for j in range(t_steps):
            phase = proj * ts[j]
            loss = loss + ((torch.cos(phase).mean(0) - target[j]) ** 2
                           + torch.sin(phase).mean(0) ** 2).mean()
        return loss / float(t_steps)

    @staticmethod
    def _barlow_loss(z_a: torch.Tensor, z_b: torch.Tensor, lam: float, mode: str):
        """Redundancy-reduction trên cặp cùng toạ độ (PLAN.md mục 5.3).

        `z_a` [N, D] (có gradient), `z_b` [N, D] (stop-grad). Chuẩn hoá từng
        chiều theo batch rồi tính ma trận tương quan chéo C. Trả (loss, diag_mean).
        mode="offdiag": chỉ phạt hạng ngoài đường chéo (thuần anti-collapse);
        mode="full": thêm hạng đường chéo (1 − C_ii)² như Barlow Twins gốc.
        """
        za = z_a.float(); zb = z_b.float()
        za = (za - za.mean(0)) / (za.std(0, unbiased=False).clamp_min(1e-5) + 1e-5)
        zb = (zb - zb.mean(0)) / (zb.std(0, unbiased=False).clamp_min(1e-5) + 1e-5)
        n = za.shape[0]
        c = (za.T @ zb) / max(n, 1)
        diag = torch.diagonal(c)
        off = c - torch.diag(diag)
        off_loss = (off ** 2).sum()
        if mode == "offdiag":
            return off_loss, diag.mean()
        return (1.0 - diag).pow(2).sum() + lam * off_loss, diag.mean()

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor, ref_b=None,
                scan_id: Optional[torch.Tensor] = None,
                scan_id_b: Optional[torch.Tensor] = None,
                control: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """`ref_b` giữ ở chữ ký chỉ để không vỡ caller cũ; không được đọc (D3):
        mọi thông tin model dùng đều nằm trong chính patch đầu vào."""
        del ref_b
        cfg = self.config
        control = control or getattr(cfg, "control", "real")
        B, device = x_a.shape[0], x_a.device

        tokens_a, pos_a = self.tokenizer(x_a)
        tokens_b, pos_b = self.tokenizer(x_b)
        amp_a = self.tokenizer.amplitude_log_ratio(x_a)  # [B, 25, 1], mục tiêu phụ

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
            # Latent của B tại đúng các probe context của A, cho loss BT trên cặp cùng toạ độ
            H_ctx_b = self._encode_target(
                tokens_b[batch_arange, ctx_idx], pos_b[batch_arange, ctx_idx])

        if control == "const" and B > 1:
            target_signal = H_tgt_b.mean(dim=0, keepdim=True).expand_as(H_tgt_b).contiguous()
        elif control == "shuf" and B > 1:
            shift = int(torch.randint(1, B, (1,), device=device).item())
            target_signal = torch.roll(H_tgt_b, shifts=shift, dims=0)
        elif control in ("real", "const", "shuf"):
            target_signal = H_tgt_b
        else:
            raise ValueError(f"control={control!r} không hợp lệ; chọn real|const|shuf")

        H_pred_b = self.predictor(H_ctx_a, tgt_pos_b)
        if getattr(cfg, "pred_loss_type", "normalized_l1") == "normalized_l1":
            pred_loss = normalized_probe_l1(H_pred_b, target_signal)
        else:
            pred_loss = F.l1_loss(H_pred_b.float(), target_signal.float())

        n_ctx = H_ctx_a.shape[1]
        flat_ctx = H_ctx_a.reshape(B * n_ctx, -1)
        scan_id_expanded = None
        scan_id_b_expanded = None
        if scan_id is not None:
            scan_id_expanded = scan_id.unsqueeze(1).expand(-1, n_ctx).reshape(-1)
            _sid_b = scan_id_b if scan_id_b is not None else scan_id
            scan_id_b_expanded = _sid_b.unsqueeze(1).expand(-1, n_ctx).reshape(-1)

        zero = torch.tensor(0.0, device=device)
        var_loss = cov_loss = vicreg_loss = sigreg_loss = zero

        if getattr(cfg, "use_vicreg", True) and (cfg.var_weight > 0 or cfg.cov_weight > 0):
            use_sc = getattr(cfg, "scan_centered_vicreg", True)
            vic_probe, var_p, cov_p = compute_vicreg_loss(
                flat_ctx, var_weight=cfg.var_weight, cov_weight=cfg.cov_weight,
                gamma=cfg.var_gamma,
                scan_id=scan_id_expanded if use_sc else None, min_group_size=2 * n_ctx)
            patch_ctx = H_ctx_a.mean(dim=1)
            vic_patch, var_t, cov_t = compute_vicreg_loss(
                patch_ctx, var_weight=cfg.var_weight, cov_weight=cfg.cov_weight,
                gamma=cfg.var_gamma,
                scan_id=scan_id if use_sc else None, min_group_size=2)
            vicreg_loss = 0.5 * (vic_probe + vic_patch)
            var_loss, cov_loss = 0.5 * (var_p + var_t), 0.5 * (cov_p + cov_t)

        sigreg_term = zero
        if float(getattr(cfg, "sigreg_weight", 0.0)) > 0:
            z_sig = (center_by_group(flat_ctx.float(), scan_id_expanded, min_group_size=2 * n_ctx)
                     if scan_id_expanded is not None else flat_ctx.float())
            sigreg_loss = self._sigreg_loss(z_sig)
            sigreg_term = float(cfg.sigreg_weight) * sigreg_loss

        # L_suff: hồi quy kênh biên độ của từng token context từ latent của nó.
        # PLAN.md viết cho h_center; wedge context không phải lúc nào cũng chứa
        # tâm nên ràng buộc áp trên mọi token context — cùng một giả thuyết
        # (latent phải giữ thông tin biên độ), và h_center ở downstream là một
        # trong các token đó khi nằm trong context.
        amp_ctx = amp_a[batch_arange, ctx_idx].squeeze(-1)  # [B, 16]
        suff_loss = zero
        suff_weight = float(getattr(cfg, "suff_weight", 0.0))
        if suff_weight > 0:
            suff_pred = self.suff_head(H_ctx_a).squeeze(-1)
            suff_loss = F.mse_loss(suff_pred.float(), amp_ctx.float())

        # CARE-PECT: phân loại token "biên độ cao hơn trung vị patch" từ latent.
        care_loss = zero
        care_weight = float(getattr(cfg, "care_weight", 0.0))
        if care_weight > 0:
            care_logits = self.care_head(H_ctx_a).squeeze(-1)
            med = amp_ctx.detach().median(dim=1, keepdim=True).values
            care_labels = (amp_ctx.detach() > med).float()
            care_loss = F.binary_cross_entropy_with_logits(
                care_logits.float(), care_labels)

        total_loss = (pred_loss + vicreg_loss + sigreg_term
                      + suff_weight * suff_loss + care_weight * care_loss)

        # Redundancy-reduction xuyên condition trên cặp cùng toạ độ (arm C0/C1)
        bt_loss = zero
        bt_diag = zero
        bt_weight = float(getattr(cfg, "bt_weight", 0.0))
        if bt_weight > 0:
            bt_loss, bt_diag = self._barlow_loss(
                H_ctx_a.reshape(-1, H_ctx_a.shape[-1]),
                H_ctx_b.reshape(-1, H_ctx_b.shape[-1]),
                lam=float(getattr(cfg, "bt_lambda", 0.005)),
                mode=str(getattr(cfg, "bt_mode", "full")))
            total_loss = total_loss + bt_weight * bt_loss
        return {
            "total_loss": total_loss,
            "pred_loss": pred_loss,
            "var_loss": var_loss,
            "cov_loss": cov_loss,
            "vicreg_loss": vicreg_loss,
            "sigreg_loss": sigreg_loss,
            "suff_loss": suff_loss,
            "care_loss": care_loss,
            "bt_loss": bt_loss,
            "bt_diag_mean": bt_diag,
            "H_ctx_a": H_ctx_a,
            "H_tgt_b": H_tgt_b,
            "H_pred_b": H_pred_b,
            "target_signal": target_signal,
        }

    def encode_all(self, x: torch.Tensor) -> torch.Tensor:
        """Latent mọi probe [B, 25, D] của một patch (context encoder)."""
        tokens, pos = self.tokenizer(x)
        return self.context_encoder(tokens, pos)

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor, **_ignored) -> torch.Tensor:
        """Dense feature downstream (PLAN.md D5): [h_center, h_center - mean(h_ring24)] -> [B, 128]."""
        h_all = self.encode_all(x)
        h_center = h_all[:, 0, :]
        h_ring = h_all[:, 1:, :].mean(dim=1)
        return torch.cat([h_center, h_center - h_ring], dim=-1)
