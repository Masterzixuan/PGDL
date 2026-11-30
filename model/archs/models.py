"""PGDL and data-driven baselines sharing one spatial backbone.

The `model` attribute intentionally preserves checkpoint state-dict keys.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import SoilMoistureBackbone

class PGDLModel(nn.Module):
    def __init__(
        self,
        img_size=[128, 256],
        window_size=8,
        patch_size=4,
        num_vars=9,
        embed_dim=768,
        num_heads=16,
        depths=[4, 4, 4, 4],
        mlp_ratio=4,
        drop_path=0.2,
        drop_rate=0.2,
        attn_drop=0.0,
        idx_sm1=0,
        idx_sm2=1,
        idx_sm3=2,
        idx_sm4=3,
        idx_p=4,
    ):
        super().__init__()
        self.idx_sm1 = idx_sm1
        self.idx_sm2 = idx_sm2
        self.idx_sm3 = idx_sm3
        self.idx_sm4 = idx_sm4
        self.idx_p = idx_p

        self.model = SoilMoistureBackbone(
            img_size=img_size,
            window_size=window_size,
            patch_size=patch_size,
            num_vars=num_vars,
            embed_dim=embed_dim,
            num_heads=num_heads,
            depths=depths,
            mlp_ratio=mlp_ratio,
            drop_path=drop_path,
            drop_rate=drop_rate,
            attn_drop=attn_drop,
            out_channels=10,
        )

    def forward(self, x, mask=None, time_code=None, noise=None):
        """
        x        : [B, C, H, W]  (normalized physical variables)
        mask     : [B, H, W] or [B, 1, H, W] or None
        time_code: [B, 2] (sin(doy), cos(doy))
        """
        sm1 = x[:, self.idx_sm1:self.idx_sm1 + 1]
        sm2 = x[:, self.idx_sm2:self.idx_sm2 + 1]
        sm3 = x[:, self.idx_sm3:self.idx_sm3 + 1]
        sm4 = x[:, self.idx_sm4:self.idx_sm4 + 1]

        P = x[:, self.idx_p:self.idx_p + 1]

        coeff = self.model(x, mask=mask, time_code=time_code, noise=noise)
        alpha_p_raw = coeff[:, 0:1]
        alpha_e1_raw = coeff[:, 1:2]
        alpha_e2_raw = coeff[:, 2:3]
        alpha_e3_raw = coeff[:, 3:4]
        alpha_e4_raw = coeff[:, 4:5]
        beta12_raw = coeff[:, 5:6]
        beta23_raw = coeff[:, 6:7]
        beta34_raw = coeff[:, 7:8]
        LE = coeff[:, 8:9]  # [B, 1, H, W]
        SH = coeff[:, 9:10]  # [B, 1, H, W]

        # constrain coefficients
        alpha_p = F.softplus(alpha_p_raw)
        alpha_e1 = F.softplus(alpha_e1_raw)
        alpha_e2 = (
            alpha_e1
            * torch.sigmoid(alpha_e2_raw)
        )
        alpha_e3 = (
            alpha_e2
            * torch.sigmoid(alpha_e3_raw)
        )
        alpha_e4 = (
            alpha_e3
            * torch.sigmoid(alpha_e4_raw)
        )
        beta12 = torch.sigmoid(beta12_raw)
        beta23 = torch.sigmoid(beta23_raw)
        beta34 = torch.sigmoid(beta34_raw)
        # layer exchange
        flow12 = beta12
        flow23 = beta23
        flow34 = beta34
        # physics update
        sm1_next = sm1 + alpha_p * P - alpha_e1 * LE - flow12
        sm2_next = sm2 + flow12 - flow23 - alpha_e2 * LE
        sm3_next = sm3 + flow23 - flow34 - alpha_e3 * LE
        sm4_next = sm4 + flow34 - alpha_e4 * LE
        # Soil moisture must remain nonnegative in normalized physics space.
        sm1_next = torch.clamp_min(sm1_next, 0.0)
        sm2_next = torch.clamp_min(sm2_next, 0.0)
        sm3_next = torch.clamp_min(sm3_next, 0.0)
        sm4_next = torch.clamp_min(sm4_next, 0.0)
        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            sm1_next = sm1_next * mask
            sm2_next = sm2_next * mask
            sm3_next = sm3_next * mask
            sm4_next = sm4_next * mask
            LE = LE * mask
            SH = SH * mask


        return (
            sm1_next,
            sm2_next,
            sm3_next,
            sm4_next,
            LE,
            SH
        )


def build_model(config, variant):
    """Create the selected model from the shared training configuration."""
    if variant not in ("pgdl", "dl"):
        raise ValueError(f"Unknown model variant: {variant}")
    cfg = config["model"]
    cls = PGDLModel
    return cls(
        img_size=cfg["img_size"], window_size=cfg["window_size"],
        patch_size=cfg["patch_size"], num_vars=cfg["num_vars"],
        embed_dim=cfg["embed_dim"], num_heads=cfg["num_heads"],
        depths=cfg["depths"], mlp_ratio=cfg["mlp_ratio"],
        drop_path=cfg["drop_path"], drop_rate=cfg["drop_rate"],
        attn_drop=cfg["attn_drop"],
        idx_sm1=cfg.get("idx_sm1", 0), idx_sm2=cfg.get("idx_sm2", 1),
        idx_sm3=cfg.get("idx_sm3", 2), idx_sm4=cfg.get("idx_sm4", 3),
        idx_p=cfg.get("idx_p", 4),
    )
