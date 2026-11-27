"""Loss functions for Part 1 microstructure bank pretraining."""

import torch


def mel_reconstruction_loss(mel_hat: torch.Tensor, mel: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked L1 mel loss + temporal delta L1 (sharpens pauses, breaths, and pitch transitions)."""
    m = mask.unsqueeze(-1)
    l1 = ((mel_hat - mel).abs() * m).sum() / (m.sum().clamp(min=1.0) * mel.shape[-1])

    dm = mask[:, 1:].unsqueeze(-1)
    d_hat = mel_hat[:, 1:] - mel_hat[:, :-1]
    d_ref = mel[:, 1:] - mel[:, :-1]
    delta_l1 = ((d_hat - d_ref).abs() * dm).sum() / (dm.sum().clamp(min=1.0) * mel.shape[-1])

    return l1 + 0.5 * delta_l1
