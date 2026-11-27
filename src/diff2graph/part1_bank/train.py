"""Stage 1B: Train the Multi-Scale SimVQ Microstructure Bank."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from diff2graph.part1_bank.data import SpeechFeatureDataset
from diff2graph.part1_bank.loss import mel_reconstruction_loss
from diff2graph.part1_bank.model import MicrostructureBank

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "data/features/expresso/manifest.jsonl"
OUT_DIR = ROOT / "checkpoints/part1_bank"
DEVICE = "cuda"

EPOCHS = 30
BATCH_SIZE = 16
CROP_FRAMES = 160  # 3.2s at 50 Hz
LR = 3e-4


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = SpeechFeatureDataset(MANIFEST, crop_frames=CROP_FRAMES, split="train")
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4, persistent_workers=True, pin_memory=True, drop_last=len(dataset) >= BATCH_SIZE,
    )

    model = MicrostructureBank(n_micro=64, n_meso=64, n_macro=64, dim=256).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)

    print(f"Training MicrostructureBank ({sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params) on {len(dataset)} clips")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        pbar = tqdm(loader, desc=f"Epoch {epoch:02d}/{EPOCHS:02d}")
        for batch in pbar:
            batch = {k: v.to(DEVICE, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mel_hat, vq_loss, act = model(
                    batch["x_acoust"], batch["x_content"], batch["x_spk"],
                    batch["mel"], batch["f0"], batch["energy"],
                )
                rec_loss = mel_reconstruction_loss(mel_hat, batch["mel"], batch["mask"])
                loss = rec_loss + vq_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            pbar.set_postfix(
                rec=f"{rec_loss.item():.3f}",
                vq=f"{vq_loss.item():.3f}",
                slots=f"{act['micro']}/{act['meso']}/{act['macro']}",
            )

        if epoch % 5 == 0 or epoch == EPOCHS:
            torch.save(model.state_dict(), OUT_DIR / "latest.pt")
            torch.save(model.export_bank(), OUT_DIR / "structure_bank.pt")

    print(f"Saved checkpoint & [192 x 256] structure bank -> {OUT_DIR}")


if __name__ == "__main__":
    main()
