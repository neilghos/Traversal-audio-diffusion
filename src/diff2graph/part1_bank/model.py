"""Stage 1B: Multi-Scale SimVQ Microstructure Bank (sequential, readable flow)."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimVQ(nn.Module):
    """Unit-normalized SimVQ codebook: 64 structure slots -> 256-dim embeddings."""

    def __init__(self, num_codes=64, dim=256, vq_dim=32):
        super().__init__()
        self.num_codes = num_codes
        self.to_vq = nn.Linear(dim, vq_dim)
        self.from_vq = nn.Linear(vq_dim, dim)
        self.register_buffer("base_codes", F.normalize(torch.randn(num_codes, vq_dim), dim=-1))
        self.code_proj = nn.Linear(vq_dim, vq_dim, bias=False)
        nn.init.orthogonal_(self.code_proj.weight)

    @property
    def codebook_vq(self):
        return F.normalize(self.code_proj(self.base_codes), dim=-1)  # (K, vq_dim)

    @property
    def codebook(self):
        return self.from_vq(self.codebook_vq)  # (K, 256) exported graph nodes

    def forward(self, z):
        B, T, _ = z.shape
        z_v = F.normalize(self.to_vq(z), dim=-1)
        flat = z_v.reshape(-1, z_v.shape[-1])
        cb = self.codebook_vq

        sim = flat @ cb.T
        idx = sim.argmax(dim=-1)
        z_q = F.embedding(idx, cb).view(B, T, -1)

        # VQ alignment + commitment + marginal entropy diversity (prevents collapse)
        probs = F.softmax(sim * 10.0, dim=-1).mean(dim=0)
        entropy = -(probs * (probs + 1e-10).log()).sum()
        div_loss = (math.log(self.num_codes) - entropy) / math.log(self.num_codes)
        vq_loss = F.mse_loss(z_q, z_v.detach()) + 0.25 * F.mse_loss(z_v, z_q.detach()) + 0.1 * div_loss

        z_out = self.from_vq(z_v + (z_q - z_v).detach())  # straight-through
        active = int((torch.bincount(idx, minlength=self.num_codes) > 0).sum().item())
        return z_out, vq_loss, active, idx.view(B, T)


class ConvNeXt1D(nn.Module):
    """1D ConvNeXt block with optional speaker AdaLN conditioning."""

    def __init__(self, dim=256, kernel_size=7, spk_cond=False):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 3), nn.GELU(), nn.Linear(dim * 3, dim))
        self.adaln = nn.Linear(dim, dim * 2) if spk_cond else None
        if self.adaln is not None:
            nn.init.zeros_(self.adaln.weight)
            nn.init.zeros_(self.adaln.bias)

    def forward(self, x, spk=None):
        h = self.norm(self.dw(x.transpose(1, 2)).transpose(1, 2))
        if self.adaln is not None and spk is not None:
            scale, shift = self.adaln(spk).chunk(2, dim=-1)
            h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return x + self.ffn(h)


class MicrostructureBank(nn.Module):
    """
    Flow:
      [x_acoust, mel, f0, energy] -> in_proj (256)
        ├── Micro (stride 1,  20ms)  -> SimVQ(64) ──┐
        ├── Meso  (stride 4,  80ms)  -> SimVQ(64) ──┼─► fuse + x_content -> Decoder(x_spk) -> mel_hat
        └── Macro (stride 16, 320ms) -> SimVQ(64) ──┘
    """

    def __init__(self, n_micro=64, n_meso=64, n_macro=64, dim=256):
        super().__init__()
        self.dim = dim
        self.n_micro, self.n_meso, self.n_macro = n_micro, n_meso, n_macro

        # 1. Input projection: WavLM acoust (768) + mel (80) + f0 (1) + energy (1) = 850
        self.in_proj = nn.Sequential(nn.Linear(768 + 80 + 2, dim), nn.LayerNorm(dim), nn.GELU())

        # 2. Micro branch (stride 1 -> 20ms)
        self.micro_enc = nn.Sequential(ConvNeXt1D(dim, 5), nn.LayerNorm(dim))
        self.micro_vq = SimVQ(n_micro, dim)
        self.micro_post = ConvNeXt1D(dim, 5)

        # 3. Meso branch (stride 4 -> 80ms)
        self.meso_down = nn.Sequential(nn.Conv1d(dim, dim, kernel_size=8, stride=4, padding=2), nn.GELU())
        self.meso_enc = nn.Sequential(ConvNeXt1D(dim, 5), nn.LayerNorm(dim))
        self.meso_vq = SimVQ(n_meso, dim)
        self.meso_post = ConvNeXt1D(dim, 5)

        # 4. Macro branch (stride 16 -> 320ms)
        self.macro_down = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=8, stride=4, padding=2), nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=8, stride=4, padding=2), nn.GELU(),
        )
        self.macro_enc = nn.Sequential(ConvNeXt1D(dim, 5), nn.LayerNorm(dim))
        self.macro_vq = SimVQ(n_macro, dim)
        self.macro_post = ConvNeXt1D(dim, 5)

        # 5. Fusion + content/speaker conditioning + Mel decoder
        self.fuse = nn.Sequential(nn.Linear(dim * 3, dim), nn.LayerNorm(dim), nn.GELU())
        self.content_proj = nn.Sequential(nn.Linear(768, dim), nn.LayerNorm(dim))
        self.spk_proj = nn.Sequential(nn.Linear(768, dim), nn.LayerNorm(dim), nn.GELU())
        self.decoder = nn.ModuleList([ConvNeXt1D(dim, 7, spk_cond=True) for _ in range(4)])
        self.mel_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 80))

    def forward(self, x_acoust, x_content, x_spk, mel, f0, energy, active_scales=("micro", "meso", "macro")):
        B, T, _ = mel.shape
        h = self.in_proj(torch.cat([x_acoust, mel, f0, energy], dim=-1))

        # Micro (20ms)
        z_micro, loss_micro, act_micro, idx_micro = self.micro_vq(self.micro_enc(h))
        z_micro = self.micro_post(z_micro)

        # Meso (80ms)
        h_meso = self.meso_down(h.transpose(1, 2)).transpose(1, 2)
        z_meso, loss_meso, act_meso, idx_meso = self.meso_vq(self.meso_enc(h_meso))
        z_meso = self.meso_post(F.interpolate(z_meso.transpose(1, 2), size=T, mode="nearest").transpose(1, 2))

        # Macro (320ms)
        h_macro = self.macro_down(h.transpose(1, 2)).transpose(1, 2)
        z_macro, loss_macro, act_macro, idx_macro = self.macro_vq(self.macro_enc(h_macro))
        z_macro = self.macro_post(F.interpolate(z_macro.transpose(1, 2), size=T, mode="nearest").transpose(1, 2))

        # Scale dropout during training so meso & macro are forced to carry structure
        if self.training:
            z_micro = z_micro * (torch.rand(B, 1, 1, device=h.device) > 0.25).to(h.dtype)
            z_meso = z_meso * (torch.rand(B, 1, 1, device=h.device) > 0.15).to(h.dtype)
        else:
            if "micro" not in active_scales:
                z_micro = torch.zeros_like(z_micro)
            if "meso" not in active_scales:
                z_meso = torch.zeros_like(z_meso)
            if "macro" not in active_scales:
                z_macro = torch.zeros_like(z_macro)

        # Fuse structure bank + content, decode conditioned on speaker
        x = self.fuse(torch.cat([z_micro, z_meso, z_macro], dim=-1)) + self.content_proj(x_content)
        spk = self.spk_proj(x_spk)
        for blk in self.decoder:
            x = blk(x, spk)

        mel_hat = self.mel_head(x)
        vq_loss = loss_micro + loss_meso + loss_macro
        active = {"micro": act_micro, "meso": act_meso, "macro": act_macro}
        self._last_details = {
            "indices": {"micro": idx_micro, "meso": idx_meso, "macro": idx_macro},
            "z_struct": torch.cat([z_micro, z_meso, z_macro], dim=-1),
        }
        return mel_hat, vq_loss, active

    @torch.no_grad()
    def export_bank(self):
        """Return unified [192, 256] structure node bank S for Part 2 & 3."""
        bank = torch.cat([self.micro_vq.codebook, self.meso_vq.codebook, self.macro_vq.codebook], dim=0).cpu()
        return {
            "bank": bank,
            "slices": {
                "micro": (0, self.n_micro),
                "meso": (self.n_micro, self.n_micro + self.n_meso),
                "macro": (self.n_micro + self.n_meso, self.n_micro + self.n_meso + self.n_macro),
            },
        }
