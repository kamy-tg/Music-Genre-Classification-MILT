"""Training objective (Eqs. (14)-(15)).

    L_total = CE(y, p_B_mil) + CE(y, p_B_mlp) + λ · L_BC
    L_BC    = (1/M) Σ_i KL( sg(p_B_mil) ‖ p_i )

The MIL-classifier bag prediction is a detached teacher; gradients of L_BC
flow only through the segment predictions p_i (§3.5). The direction of the KL
divergence is fixed in all experiments.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import MILTConfig


def bag_consistency_loss(logits_seg: torch.Tensor, logits_teacher: torch.Tensor,
                         mask: torch.Tensor) -> torch.Tensor:
    """Eq. (14): mean KL(sg(p_B_mil) ‖ p_i) over the real segments."""
    with torch.no_grad():
        teacher = torch.softmax(logits_teacher.detach(), dim=-1)   # sg(·)
    student = torch.log_softmax(logits_seg, dim=-1)                # p_i
    kl = (teacher.unsqueeze(1) * (teacher.unsqueeze(1) - student)).sum(-1)
    kl = kl * mask                                                 # (B, M)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (kl.sum(dim=1) / denom).mean()


def milt_loss(outputs: dict, y: torch.Tensor, cfg: MILTConfig) -> dict:
    """Eq. (15). `outputs` is the dict returned by MILTModel.forward."""
    ce_mil = F.cross_entropy(outputs["logits_bag_mil"], y)
    ce_mlp = F.cross_entropy(outputs["logits_bag_mlp"], y)
    l_bc = bag_consistency_loss(outputs["logits_seg"],
                                outputs["logits_bag_mil"], outputs["mask"])
    total = ce_mil + ce_mlp + cfg.lambda_consistency * l_bc
    return {"loss": total, "ce_mil": ce_mil.detach(), "ce_mlp": ce_mlp.detach(),
            "l_bc": l_bc.detach()}
