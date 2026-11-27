"""Held-out validation evaluation for Part 1 Microstructure Bank:
1. Residual gain & scale ablation (full vs no-bank vs micro/meso/macro-only)
2. Codebook utilization & perplexity
3. Purity linear probes (style accuracy HIGH vs speaker accuracy LOW)
4. Acoustic grounding per slot (mean energy, F0, top styles)
"""

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from diff2graph.part1_bank.data import SpeechFeatureDataset
from diff2graph.part1_bank.loss import mel_reconstruction_loss
from diff2graph.part1_bank.model import MicrostructureBank

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "data/features/expresso/manifest.jsonl"
CKPT_PATH = ROOT / "checkpoints/part1_bank/latest.pt"
DEVICE = "cuda"


@torch.inference_mode()
def eval_ablation(model, loader, active_scales):
    total_loss, n = 0.0, 0
    for batch in loader:
        b = {k: v.to(DEVICE, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mel_hat, _, _ = model(
                b["x_acoust"], b["x_content"], b["x_spk"], b["mel"], b["f0"], b["energy"],
                active_scales=active_scales,
            )
            loss = mel_reconstruction_loss(mel_hat, b["mel"], b["mask"])
        total_loss += float(loss.item())
        n += 1
    return total_loss / max(n, 1)


def linear_probe(X: torch.Tensor, labels: list[str], name: str):
    """Train a quick linear classifier on the first 70% of val clips, test on last 30%."""
    uniq = sorted(set(labels))
    label2id = {k: i for i, k in enumerate(uniq)}
    y = torch.tensor([label2id[l] for l in labels], dtype=torch.long)

    # Deterministic shuffle for probe train/test split
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(y), generator=g)
    cut = int(0.7 * len(y))
    X_tr, y_tr = X[perm[:cut]].to(DEVICE), y[perm[:cut]].to(DEVICE)
    X_te, y_te = X[perm[cut:]].to(DEVICE), y[perm[cut:]].to(DEVICE)

    clf = nn.Linear(X.shape[1], len(uniq)).to(DEVICE)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(150):
        opt.zero_grad()
        loss = F.cross_entropy(clf(X_tr), y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        acc = float((clf(X_te).argmax(dim=-1) == y_te).float().mean().item())
        chance = 1.0 / len(uniq)
    print(f"  {name:18s}: acc={acc * 100:5.1f}%  (chance={chance * 100:4.1f}%, {len(uniq)} classes)")


def main():
    val_ds = SpeechFeatureDataset(MANIFEST, crop_frames=160, split="val")
    loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    model = MicrostructureBank(n_micro=64, n_meso=64, n_macro=64, dim=256).to(DEVICE).eval()
    model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True))
    print(f"Loaded {CKPT_PATH} | Held-out val set: {len(val_ds)} clips")

    # 1. Residual Gain & Scale Ablation
    print("\n[1] Held-out Mel Reconstruction Loss (lower = better)")
    for label, scales in [
        ("Full bank", ("micro", "meso", "macro")),
        ("No bank (content+spk)", ()),
        ("Micro only", ("micro",)),
        ("Meso only", ("meso",)),
        ("Macro only", ("macro",)),
    ]:
        val_rec = eval_ablation(model, loader, scales)
        print(f"  {label:24s}: {val_rec:.4f}")

    # 2, 3, 4. Collect slot usage, pooled embeddings, and acoustic stats
    counts = {s: torch.zeros(64, dtype=torch.long) for s in ("micro", "meso", "macro")}
    slot_energy = {s: defaultdict(list) for s in ("micro", "meso", "macro")}
    slot_f0 = {s: defaultdict(list) for s in ("micro", "meso", "macro")}
    slot_styles = {s: defaultdict(Counter) for s in ("micro", "meso", "macro")}

    clip_embs, clip_styles, clip_spks = [], [], []

    with torch.inference_mode():
        for batch in tqdm(loader, desc="Collecting val stats"):
            b = {k: v.to(DEVICE, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model(b["x_acoust"], b["x_content"], b["x_spk"], b["mel"], b["f0"], b["energy"])

            details = model._last_details
            # Mean-pool [z_micro, z_meso, z_macro] over valid frames for linear probes
            m = b["mask"].unsqueeze(-1)
            pooled = (details["z_struct"].float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            clip_embs.append(pooled.cpu())
            clip_styles.extend(batch["style"])
            clip_spks.extend(batch["speaker_id"])

            f0_cpu = batch["f0"].squeeze(-1)        # (B, T)
            en_cpu = batch["energy"].squeeze(-1)    # (B, T)
            for s, stride in [("micro", 1), ("meso", 4), ("macro", 16)]:
                idxs = details["indices"][s].cpu()  # (B, T // stride)
                counts[s] += torch.bincount(idxs.reshape(-1), minlength=64)
                f0_s = f0_cpu[:, ::stride]
                en_s = en_cpu[:, ::stride]
                for i in range(idxs.shape[0]):
                    st = batch["style"][i]
                    for t_idx, code in enumerate(idxs[i].tolist()):
                        slot_styles[s][code][st] += 1
                        slot_energy[s][code].append(float(en_s[i, t_idx]))
                        slot_f0[s][code].append(float(f0_s[i, t_idx]))

    print("\n[2] Codebook Utilization & Perplexity (target: balanced usage across 64 slots)")
    for s in ("micro", "meso", "macro"):
        c = counts[s].float()
        active = int((c > 0).sum().item())
        p = c / c.sum().clamp(min=1.0)
        ppl = float(math.exp(-(p * (p + 1e-10).log()).sum().item()))
        print(f"  {s:6s}: active={active:2d}/64 | perplexity={ppl:5.1f}/64")

    print("\n[3] Purity Linear Probes (style should be HIGH, speaker_id should be LOW)")
    X_all = torch.cat(clip_embs, dim=0)
    linear_probe(X_all, clip_styles, "Style probe")
    linear_probe(X_all, clip_spks, "Speaker ID probe")

    print("\n[4] Top-5 Active Slots Acoustic Grounding")
    for s in ("micro", "meso", "macro"):
        print(f"  -- {s.upper()} --")
        top5 = torch.topk(counts[s], k=5).indices.tolist()
        for code in top5:
            mean_e = float(np.mean(slot_energy[s][code])) if slot_energy[s][code] else 0.0
            mean_f0 = float(np.mean(slot_f0[s][code])) if slot_f0[s][code] else 0.0
            top_st = ", ".join(f"{k}:{v}" for k, v in slot_styles[s][code].most_common(3))
            print(f"    slot {code:02d} ({int(counts[s][code]):5d} frames): logE={mean_e:+.2f}, normF0={mean_f0:+.2f} | {top_st}")


if __name__ == "__main__":
    main()
