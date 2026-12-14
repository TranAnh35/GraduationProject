"""
Physical Waveform-Agnostic Dual-Domain Tokenizer for Cross-Condition PECT-JEPA.

Single canonical tokenizer (exp70 lineage). Each spatial coordinate's temporal
waveform is mapped to a fused dual-domain token:

1. Time domain (embed_dim // 2):
   - per-probe unit-variance waveform shape x_norm (128 samples),
   - patch-consistent polarity alignment (center probe 0 dominant peak),
   - physical anchors t_peak, log V_pp, log energy,
   - bi-directional spatial energy contrast
       Delta E_local = log(1 + E_probe) - log(1 + E_context_ring)
       |Delta E_local|,
     where E_probe is the per-probe temporal variance and E_context_ring the mean
     over the other 24 probes of the same patch,
   - optional global background anchor
       Delta E_global = log(1 + E_probe) - log(1 + E_bg_ref),
     with E_bg_ref the median energy of the scan's four defect-free corner
     patches. Delta E_local loses contrast inside wide defects (the context ring
     sits inside the defect); the corner anchor keeps it.
2. Spectral domain (embed_dim - embed_dim // 2): energy-weighted Dodd-Deeds
   harmonics k = 1..K (phase, log-magnitude, saliency-gated phase, centroid,
   spectral spread), with the DC bin removed.
3. Positional embedding: continuous 2D coordinate MLP (dr, dc) -> R^D.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from ..configs.config import TOKENIZER_ARCHITECTURES, CrossConditionConfig
    from ..data.topologies import get_spatial_topology_offsets
except ImportError:  # Allow legacy top-level ``models.tokenizer`` imports.
    from configs.config import TOKENIZER_ARCHITECTURES, CrossConditionConfig
    from data.topologies import get_spatial_topology_offsets


def continuous_phasor(theta: torch.Tensor, saliency: torch.Tensor):
    """Continuous saliency-weighted phasor (sqrt(s)cos(theta), sqrt(s)sin(theta)).

    `theta/pi` jumps by +-2 across the +-pi branch cut, and a low-energy bin has an
    arbitrary (noise-driven) phase, so the legacy phase feature is discontinuous
    exactly where the Dodd-Deeds signal is absent (FM16). The phasor is continuous
    and its amplitude vanishes with the bin energy.
    """
    root_sal = torch.sqrt(saliency.clamp_min(1e-8))
    return root_sal * torch.cos(theta), root_sal * torch.sin(theta)


class DualDomainTokenizer(nn.Module):
    """
    Continuous Dual-Domain Tokenizer for the 25-probe concentric star topology.
    Input: [B, 5, 5, C] -> Output: tokens [B, 25, D], pos [B, 25, D]
    """

    def __init__(self, config: Optional[CrossConditionConfig] = None):
        super().__init__()
        if config is None:
            config = CrossConditionConfig()
        self.config = config

        self.num_tokens = 25
        self.temporal_samples = config.temporal_samples
        self.embed_dim = config.embed_dim
        self.num_harmonics = min(config.num_harmonics, config.temporal_samples // 2)
        self.global_bg_energy_anchor = bool(getattr(config, "global_bg_energy_anchor", False))

        self.time_dim = config.embed_dim // 2
        self.freq_dim = config.embed_dim - self.time_dim

        # EXP-72B: multi-scale continuous 1D temporal conv stem. 'linear' keeps the
        # legacy parameter surface byte-identical (no conv modules created).
        self.tokenizer_arch = str(getattr(config, "tokenizer_arch", "linear"))
        if self.tokenizer_arch == "multiscale_conv":
            stem_ch = 8
            # Shift-invariant sliding kernels over the whole 128-sample trace:
            # k=3 -> slope/edge, k=7 -> peak morphology, k=15 (dilation 2, receptive
            # field 29) -> eddy-current decay envelope. No discrete time slicing.
            self.conv_k3 = nn.Conv1d(1, stem_ch, kernel_size=3, padding=1, bias=False)
            self.conv_k7 = nn.Conv1d(1, stem_ch, kernel_size=7, padding=3, bias=False)
            self.conv_k15 = nn.Conv1d(1, stem_ch, kernel_size=15, padding=14, dilation=2, bias=False)
            self.stem_norm = nn.GroupNorm(num_groups=3, num_channels=stem_ch * 3)
            self.stem_pw = nn.Conv1d(stem_ch * 3, 16, kernel_size=1, bias=True)
            # x_norm [C] + (avg_pool 16 + max_pool 16) + t_peak + V_pp + energy
            # + Delta E_local + |Delta E_local| (+ Delta E_global)
            time_input_dim = self.temporal_samples + 32 + 5 + int(self.global_bg_energy_anchor)
            # cos_phasor [K] + sin_phasor [K] + log-mag [K] + phase_gated [K]
            # + centroid + spread
            freq_input_dim = self.num_harmonics * 4 + 2
        elif self.tokenizer_arch == "wiener_rtf":
            self.conv_k3 = None
            self.conv_k7 = None
            self.conv_k15 = None
            self.stem_norm = None
            self.stem_pw = None
            self.wiener_rtf_lam = float(getattr(config, "wiener_rtf_lam", 1e-3))

            # Time/impulse branch: asinh(h_rtf) [C] + res_energy_ratio + rtf_energy
            # + t_peak_rtf + Delta E_local + |Delta E_local| (+ Delta E_global)
            time_input_dim = self.temporal_samples + 5 + int(self.global_bg_energy_anchor)
            # Spectral RTF branch: cos_phasor [K] + sin_phasor [K] + log-mag [K]
            # + centroid + spread
            freq_input_dim = self.num_harmonics * 3 + 2
        elif self.tokenizer_arch == "wiener_rtf_hybrid":
            self.conv_k3 = None
            self.conv_k7 = None
            self.conv_k15 = None
            self.stem_norm = None
            self.stem_pw = None
            self.wiener_rtf_lam = float(getattr(config, "wiener_rtf_lam", 1e-3))

            self.rtf_time_dim = self.time_dim // 2
            self.rtf_energy_dim = self.time_dim - self.rtf_time_dim
            self.energy_proj = nn.Linear(7, self.rtf_energy_dim)
            self.time_sub_norm = nn.LayerNorm(self.rtf_time_dim)
            self.energy_sub_norm = nn.LayerNorm(self.rtf_energy_dim)
            self.freq_sub_norm = nn.LayerNorm(self.freq_dim)
            self.time_proj = nn.Linear(self.temporal_samples, self.rtf_time_dim)
            self.freq_proj = nn.Linear(self.num_harmonics * 5 + 2, self.freq_dim)
        elif self.tokenizer_arch in ("linear", "linear_rel", "linear_bgres"):
            self.conv_k3 = None
            self.conv_k7 = None
            self.conv_k15 = None
            self.stem_norm = None
            self.stem_pw = None

            # 1. Time branch: x_norm [C] + t_peak + V_pp + energy + Delta E_local
            #    + |Delta E_local| (+ Delta E_global); linear_rel replaces the two
            #    absolute anchors by three relative ones (C+6).
            _anchor_n = 6 if self.tokenizer_arch in ("linear_rel", "linear_bgres") else 5
            time_input_dim = self.temporal_samples + _anchor_n + int(self.global_bg_energy_anchor)

            # 2. Spectral branch: phase [K] + log-mag [K] + phase_gated [K] + centroid + spread
            freq_input_dim = self.num_harmonics * 3 + 2
        else:
            # No silent fallback: an unknown arch used to build the legacy stem while
            # the run config claimed a different architecture.
            raise ValueError(
                f"tokenizer_arch={self.tokenizer_arch!r} is not implemented; "
                f"expected one of {sorted(TOKENIZER_ARCHITECTURES)}"
            )

        if self.tokenizer_arch != "wiener_rtf_hybrid":
            self.energy_proj = None
            self.time_sub_norm = None
            self.energy_sub_norm = None
            self.freq_sub_norm = None
            self.time_proj = nn.Linear(time_input_dim, self.time_dim)
            self.freq_proj = nn.Linear(freq_input_dim, self.freq_dim)

        # 3. Layer normalization and dropout
        self.norm = nn.LayerNorm(config.embed_dim)
        self.drop = nn.Dropout(config.dropout)

        # 4. Continuous 2D positional embedding for the 25 star probes.
        offsets = get_spatial_topology_offsets(
            topology=getattr(config, "spatial_topology", "concentric_star"),
            star_radii=tuple(getattr(config, "star_radii", (2, 4, 7))),
            grid_size=getattr(config, "grid_size", 5),
        )
        max_r = float(max(1.0, float(abs(offsets).max())))
        self.register_buffer(
            "norm_coords",
            torch.tensor(offsets, dtype=torch.float32).unsqueeze(0) / max_r,
            persistent=False,
        )
        self.pos_mlp = nn.Sequential(
            nn.Linear(2, config.embed_dim),
            nn.GELU(),
            nn.Linear(config.embed_dim, config.embed_dim),
        )
        nn.init.trunc_normal_(self.pos_mlp[0].weight, std=0.02)
        nn.init.zeros_(self.pos_mlp[0].bias)
        nn.init.trunc_normal_(self.pos_mlp[2].weight, std=0.02)
        nn.init.zeros_(self.pos_mlp[2].bias)

        # Precomputed spectral-moment frequency grid (hoisted out of the hot loop)
        k_grid = torch.linspace(0.1, 1.0, self.num_harmonics, dtype=torch.float32).view(1, 1, -1)
        self.register_buffer("k_grid", k_grid, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        bg_ref_energy: Optional[torch.Tensor] = None,
        ref_patch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, 5, 5, C] raw 5x5 C-scan patch (C temporal samples).
            bg_ref_energy: optional [B], [B, 1] or [B, 1, 1] per-sample sound-metal
                background energy (per-probe temporal variance units). Only consumed
                when global_bg_energy_anchor is enabled; when absent, the patch
                median probe energy is used as the anchor so train/inference stay
                consistent for callers that do not have a full scan.
            ref_patch: optional [B, 5, 5, C] sound-metal reference patch from the
                same scan (consumed by tokenizer_arch='wiener_rtf'; falls back to
                patch median trace when None).
        Returns:
            tokens: [B, 25, D] fused dual-domain tokens.
            pos:    [B, 25, D] spatial positional embeddings.
        """
        if x.ndim == 3:
            x = x.unsqueeze(0)
        B, H, W, C = x.shape
        assert H == 5 and W == 5, f"Expected 5x5 patch, got {H}x{W}"
        assert C == self.temporal_samples, f"Expected {self.temporal_samples} channels, got {C}"

        x_flat = x.reshape(B, self.num_tokens, C)

        if self.tokenizer_arch == "wiener_rtf":
            x_fp32 = x_flat.float()
            std_t = x_fp32.std(dim=-1, keepdim=True, correction=0) + 1e-6
            e_probe = std_t ** 2                                  # [B, 25, 1]
            e_context = e_probe[:, 1:, :].mean(dim=1, keepdim=True) + 1e-8
            rel_energy = torch.log1p(e_probe) - torch.log1p(e_context)

            if ref_patch is not None:
                rf = ref_patch.reshape(B, -1, C).float()
                y_bg = torch.median(rf, dim=1, keepdim=True).values  # [B, 1, C]
            else:
                y_bg = torch.median(x_fp32, dim=1, keepdim=True).values

            x_ac = x_fp32 - x_fp32.mean(dim=-1, keepdim=True)
            y_ac = y_bg - y_bg.mean(dim=-1, keepdim=True)

            X_f = torch.fft.rfft(x_ac, dim=-1)                    # [B, 25, C//2 + 1]
            Y_f = torch.fft.rfft(y_ac, dim=-1)                    # [B, 1, C//2 + 1]
            S_f = X_f - Y_f
            P_y = Y_f.real ** 2 + Y_f.imag ** 2
            P_y_scale = P_y.mean(dim=-1, keepdim=True).clamp_min(1e-12)
            denom = P_y + self.wiener_rtf_lam * P_y_scale
            H_rtf = (S_f * torch.conj(Y_f)) / denom               # [B, 25, C//2 + 1]

            h_rtf = torch.fft.irfft(H_rtf, n=C, dim=-1)           # [B, 25, C]
            h_comp = torch.asinh(h_rtf)

            res_ac = x_ac - y_ac
            e_y = (y_ac ** 2).mean(dim=-1, keepdim=True).clamp_min(1e-12)
            res_energy_ratio = torch.log1p((res_ac ** 2).mean(dim=-1, keepdim=True) / e_y)
            rtf_energy = torch.log1p((h_rtf ** 2).mean(dim=-1, keepdim=True))
            t_peak_rtf = torch.argmax(torch.abs(h_rtf), dim=-1, keepdim=True).float() / float(C)

            time_feats = [h_comp, res_energy_ratio, rtf_energy, t_peak_rtf, rel_energy, torch.abs(rel_energy)]
            if self.global_bg_energy_anchor:
                if bg_ref_energy is None:
                    e_bg_ref = torch.median(e_probe, dim=1, keepdim=True).values
                else:
                    e_bg_ref = bg_ref_energy.reshape(B, 1, 1).to(dtype=e_probe.dtype, device=e_probe.device)
                rel_energy_global = torch.log1p(e_probe) - torch.log1p(e_bg_ref)
                time_feats.append(rel_energy_global)
            z_time = self.time_proj(torch.cat(time_feats, dim=-1).to(x_flat.dtype))

            H_harm = H_rtf[..., 1:self.num_harmonics + 1]
            mag_linear = torch.sqrt(H_harm.real ** 2 + H_harm.imag ** 2 + 1e-12)
            mag = torch.log1p(mag_linear)
            power = H_harm.real ** 2 + H_harm.imag ** 2
            saliency = power / (torch.sum(power, dim=-1, keepdim=True) + 1e-8)
            weight = torch.sqrt(saliency.clamp_min(0.0) + 1e-12)
            cos_phasor = weight * (H_harm.real / mag_linear)
            sin_phasor = weight * (H_harm.imag / mag_linear)

            k_idx = self.k_grid.to(dtype=saliency.dtype, device=saliency.device)
            f_c = torch.sum(k_idx * saliency, dim=-1, keepdim=True)
            f_spread = torch.sqrt(torch.sum(((k_idx - f_c) ** 2) * saliency, dim=-1, keepdim=True) + 1e-8)
            spectral_feat = torch.cat([cos_phasor, sin_phasor, mag, f_c, f_spread], dim=-1).to(x_flat.dtype)
            z_freq = self.freq_proj(spectral_feat)

            tokens = self.drop(self.norm(torch.cat([z_time, z_freq], dim=-1)))
            coords = self.norm_coords.to(dtype=tokens.dtype, device=tokens.device)
            pos = self.pos_mlp(coords).expand(B, -1, -1)
            return tokens, pos

        if self.tokenizer_arch == "wiener_rtf_hybrid":
            x_fp32 = x_flat.float()
            if ref_patch is not None:
                rf = ref_patch.reshape(B, -1, C).float()
                y_bg = torch.median(rf, dim=1, keepdim=True).values  # [B, 1, C]
            else:
                y_bg = torch.median(x_fp32, dim=1, keepdim=True).values

            x_ac = x_fp32 - x_fp32.mean(dim=-1, keepdim=True)
            y_ac = y_bg - y_bg.mean(dim=-1, keepdim=True)

            X_f = torch.fft.rfft(x_ac, dim=-1)                    # [B, 25, C//2 + 1]
            Y_f = torch.fft.rfft(y_ac, dim=-1)                    # [B, 1, C//2 + 1]
            S_f = X_f - Y_f
            P_y = Y_f.real ** 2 + Y_f.imag ** 2
            P_y_max = P_y.amax(dim=-1, keepdim=True).clamp_min(1e-12)
            denom = P_y + self.wiener_rtf_lam * P_y_max
            H_rtf = (S_f * torch.conj(Y_f)) / denom               # [B, 25, C//2 + 1]
            h_rtf = torch.fft.irfft(H_rtf, n=C, dim=-1)           # [B, 25, C]

            # Subspace 1: RTF impulse response (16D)
            z_t = self.time_sub_norm(self.time_proj(torch.asinh(h_rtf).to(x_flat.dtype)))

            # Subspace 2: Explicit energy/amplitude residual contrasts (16D)
            rms_bg = torch.sqrt((y_ac ** 2).mean(dim=-1, keepdim=True).clamp_min(1e-12))
            dy = (x_ac - y_ac) / rms_bg
            vpp_res = torch.log1p((dy.amax(dim=-1, keepdim=True) - dy.amin(dim=-1, keepdim=True)).clamp_min(0.0))
            rms_res = torch.log1p(torch.sqrt((dy ** 2).mean(dim=-1, keepdim=True) + 1e-12))
            rtf_energy = torch.log1p((h_rtf ** 2).mean(dim=-1, keepdim=True))

            e_probe = (x_ac ** 2).mean(dim=-1, keepdim=True)
            e_context = e_probe[:, 1:, :].mean(dim=1, keepdim=True) + 1e-8
            d_loc = torch.log1p(e_probe) - torch.log1p(e_context)
            e_bg = (y_ac ** 2).mean(dim=-1, keepdim=True) + 1e-8
            d_glob = torch.log1p(e_probe) - torch.log1p(e_bg)
            t_peak_rtf = torch.argmax(torch.abs(h_rtf), dim=-1, keepdim=True).float() / float(C)

            energy_feat = torch.cat(
                [vpp_res, rms_res, rtf_energy, d_loc, torch.abs(d_loc), d_glob, t_peak_rtf],
                dim=-1,
            ).to(x_flat.dtype)
            z_e = self.energy_sub_norm(self.energy_proj(energy_feat))

            # Subspace 3: Spectral RTF + SNR-weighted real/imag/mag + spectral moments (32D)
            H_harm = H_rtf[..., 1:self.num_harmonics + 1]
            w_snr = (P_y[..., 1:self.num_harmonics + 1] / denom[..., 1:self.num_harmonics + 1]).expand_as(H_harm.real)
            re_r = torch.asinh(H_harm.real)
            im_r = torch.asinh(H_harm.imag)
            mag_r = torch.log1p(torch.sqrt(H_harm.real ** 2 + H_harm.imag ** 2 + 1e-12))
            w_re = torch.asinh(w_snr * H_harm.real)
            w_im = torch.asinh(w_snr * H_harm.imag)

            power = H_harm.real ** 2 + H_harm.imag ** 2
            saliency = power / (torch.sum(power, dim=-1, keepdim=True) + 1e-8)
            k_idx = self.k_grid.to(dtype=saliency.dtype, device=saliency.device)
            f_c = torch.sum(k_idx * saliency, dim=-1, keepdim=True)
            f_spread = torch.sqrt(torch.sum(((k_idx - f_c) ** 2) * saliency, dim=-1, keepdim=True) + 1e-8)

            spectral_feat = torch.cat(
                [re_r, im_r, mag_r, w_re, w_im, f_c, f_spread],
                dim=-1,
            ).to(x_flat.dtype)
            z_f = self.freq_sub_norm(self.freq_proj(spectral_feat))

            tokens = self.drop(self.norm(torch.cat([z_t, z_e, z_f], dim=-1)))
            coords = self.norm_coords.to(dtype=tokens.dtype, device=tokens.device)
            pos = self.pos_mlp(coords).expand(B, -1, -1)
            return tokens, pos

        mean_t = x_flat.mean(dim=-1, keepdim=True)
        std_t = x_flat.std(dim=-1, keepdim=True, correction=0) + 1e-6          # [B, 25, 1]
        x_norm = (x_flat - mean_t) / std_t
        x_for_aligned = x_flat
        if self.tokenizer_arch == "linear_bgres":
            # Shape in the common-reference frame: residual against the same-scan
            # background waveform, scaled by its peak-to-peak. Invariant to any
            # common additive shift of probe and reference.
            if ref_patch is not None:
                bg_wave0 = torch.median(ref_patch.reshape(B, -1, C).float(), dim=1, keepdim=True).values
            else:
                bg_wave0 = torch.median(x_flat.float(), dim=1, keepdim=True).values
            bg_ptp0 = (bg_wave0.amax(dim=-1, keepdim=True) - bg_wave0.amin(dim=-1, keepdim=True)).clamp_min(1e-6)
            x_norm = (x_flat.float() - bg_wave0) / bg_ptp0
            x_for_aligned = x_flat.float() - bg_wave0

        # --- 1. Patch-consistent polarity alignment -------------------------
        # The dominant peak of the center probe defines the sign for the whole
        # patch, resolving TMR/Hall polarity inversion without per-probe
        # checkerboard flips or root-saliency spectral starvation.
        idx_p0 = torch.argmax(torch.abs(x_norm[:, 0:1, :]), dim=-1, keepdim=True)
        val_p0 = torch.gather(x_norm[:, 0:1, :], -1, idx_p0)
        sign_patch = torch.where(val_p0 >= 0, torch.ones_like(val_p0), -torch.ones_like(val_p0))
        x_norm = x_norm * sign_patch
        x_aligned = x_for_aligned * sign_patch

        # --- 2. Transient anchors and spatial energy contrast ----------------
        t_peak = torch.argmax(torch.abs(x_norm), dim=-1, keepdim=True).float() / float(C)
        v_max = x_aligned.max(dim=-1, keepdim=True).values
        v_min = x_aligned.min(dim=-1, keepdim=True).values
        v_pp = torch.log1p(torch.clamp(v_max - v_min, min=0.0))
        energy_t = torch.log1p(torch.mean(x_aligned ** 2, dim=-1, keepdim=True))

        e_probe = std_t ** 2                                      # [B, 25, 1]
        e_context = e_probe[:, 1:, :].mean(dim=1, keepdim=True) + 1e-8
        rel_energy = torch.log1p(e_probe) - torch.log1p(e_context)  # [B, 25, 1]

        time_feats = [x_norm, t_peak, v_pp, energy_t, rel_energy, torch.abs(rel_energy)]
        if self.tokenizer_arch in ("linear_rel", "linear_bgres"):
            # Common-reference anchors: level/scale of each probe relative to the
            # same-scan background reference waveform (median of the reference
            # patch, falling back to the patch median). Invariant to a common
            # additive shift of probe+reference by construction; the absolute
            # v_pp/energy anchors are replaced, keeping the feature count.
            if ref_patch is not None:
                bg_wave = torch.median(ref_patch.reshape(B, -1, C).float(), dim=1, keepdim=True).values
            else:
                bg_wave = torch.median(x_flat.float(), dim=1, keepdim=True).values
            bg_mean = bg_wave.mean(dim=-1, keepdim=True)
            bg_std = bg_wave.std(dim=-1, keepdim=True, correction=0) + 1e-6
            bg_ptp = (bg_wave.amax(dim=-1, keepdim=True) - bg_wave.amin(dim=-1, keepdim=True)).clamp_min(1e-6)
            rel_mean = (mean_t - bg_mean) / bg_std
            rel_logstd = torch.log(std_t / bg_std)
            rel_logptp = torch.log(torch.clamp(v_max - v_min, min=0.0) / bg_ptp + 1e-6)
            time_feats = [x_norm, t_peak, rel_mean, rel_logstd, rel_logptp,
                          rel_energy, torch.abs(rel_energy)]
        if self.tokenizer_arch == "multiscale_conv" and self.conv_k3 is not None:
            x_1d = x_norm.reshape(B * self.num_tokens, 1, C)
            b3 = self.conv_k3(x_1d)
            b7 = self.conv_k7(x_1d)
            b15 = self.conv_k15(x_1d)
            h_stem = F.gelu(self.stem_norm(torch.cat([b3, b7, b15], dim=1)))
            h_stem = F.gelu(self.stem_pw(h_stem))   # [B*25, 16, C]
            conv_avg = h_stem.mean(dim=-1).reshape(B, self.num_tokens, 16)
            conv_max = h_stem.amax(dim=-1).reshape(B, self.num_tokens, 16)
            time_feats = [x_norm, conv_avg, conv_max, t_peak, v_pp, energy_t,
                          rel_energy, torch.abs(rel_energy)]
        if self.global_bg_energy_anchor:
            if bg_ref_energy is None:
                e_bg_ref = torch.median(e_probe, dim=1, keepdim=True).values
            else:
                e_bg_ref = bg_ref_energy.reshape(B, 1, 1).to(dtype=e_probe.dtype, device=e_probe.device)
            rel_energy_global = torch.log1p(e_probe) - torch.log1p(e_bg_ref)
            time_feats.append(rel_energy_global)
        z_time = self.time_proj(torch.cat(time_feats, dim=-1))     # [B, 25, time_dim]

        # --- 3. Spectral domain: energy-weighted Dodd-Deeds harmonics --------
        x_fp32 = x_aligned.float()
        x_fft = torch.fft.rfft(x_fp32, dim=-1)                    # [B, 25, C//2 + 1]
        x_harmonics = x_fft[..., 1:self.num_harmonics + 1]        # drop DC bin 0

        theta = torch.angle(x_harmonics)                          # [B, 25, K] in [-pi, pi]
        phase = theta / torch.pi                                  # [-1, 1]
        mag_linear = torch.abs(x_harmonics)
        mag = torch.log1p(mag_linear)

        power = mag_linear ** 2
        saliency = power / (torch.sum(power, dim=-1, keepdim=True) + 1e-8)
        phase_gated = saliency * phase

        k_idx = self.k_grid.to(dtype=saliency.dtype, device=saliency.device)
        f_c = torch.sum(k_idx * saliency, dim=-1, keepdim=True)
        f_spread = torch.sqrt(torch.sum(((k_idx - f_c) ** 2) * saliency, dim=-1, keepdim=True) + 1e-8)

        if self.tokenizer_arch == "multiscale_conv":
            # Continuous saliency-weighted phasor: no +-pi branch cut (FM16) and
            # low-energy bins contribute ~0 amplitude instead of an arbitrary phase.
            cos_phasor, sin_phasor = continuous_phasor(theta, saliency)
            spectral_feat = torch.cat(
                [cos_phasor, sin_phasor, mag, phase_gated, f_c, f_spread], dim=-1
            ).to(x_flat.dtype)
        else:
            spectral_feat = torch.cat([phase, mag, phase_gated, f_c, f_spread], dim=-1).to(x_flat.dtype)
        z_freq = self.freq_proj(spectral_feat)                    # [B, 25, freq_dim]

        # --- 4. Dual-domain fusion ------------------------------------------
        tokens = self.drop(self.norm(torch.cat([z_time, z_freq], dim=-1)))
        coords = self.norm_coords.to(dtype=tokens.dtype, device=tokens.device)
        pos = self.pos_mlp(coords).expand(B, -1, -1)
        return tokens, pos
