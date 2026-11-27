"""Dataset loader for cached Stage 1A speech features with deterministic train/val split."""

import json
import random
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parents[3]


class SpeechFeatureDataset(Dataset):
    """Loads cached fp16 .pt features and pairs speaker embeddings from a different clip."""

    def __init__(
        self,
        manifest_path: Path = ROOT / "data/features/expresso/manifest.jsonl",
        crop_frames: int = 160,
        split: str = "train",
        val_mod: int = 10,
    ):
        all_records = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in all_records:
            p = Path(r["feat_path"])
            if not p.is_absolute():
                r["feat_path"] = str(ROOT / p)

        if split == "all":
            self.records = all_records
        elif split == "val":
            self.records = [r for r in all_records if (zlib.crc32(r["id"].encode()) % val_mod) == 0]
        elif split == "train":
            self.records = [r for r in all_records if (zlib.crc32(r["id"].encode()) % val_mod) != 0]
        else:
            raise ValueError(f"Unknown split={split!r}, expected 'train', 'val', or 'all'")

        self.crop_frames = (crop_frames // 16) * 16  # multiple of 16 for stride-16 macro branch

        self.by_speaker = {}
        for i, rec in enumerate(self.records):
            self.by_speaker.setdefault(rec["speaker_id"], []).append(i)

    def __len__(self):
        return len(self.records)

    def _crop_or_pad(self, x, start):
        T = x.shape[0]
        if T >= self.crop_frames:
            return x[start : start + self.crop_frames]
        return F.pad(x, (0, 0, 0, self.crop_frames - T))

    def __getitem__(self, idx):
        rec = self.records[idx]
        d = torch.load(rec["feat_path"], map_location="cpu", weights_only=True)
        T = d["mel"].shape[0]
        start = random.randint(0, max(0, T - self.crop_frames)) if T > self.crop_frames else 0

        # Use another utterance from the same speaker so x_spk carries timbre only, not prosody
        cands = self.by_speaker.get(rec["speaker_id"], [idx])
        if len(cands) > 1:
            other = random.choice([i for i in cands if i != idx])
            x_spk = torch.load(self.records[other]["feat_path"], map_location="cpu", weights_only=True)["x_spk"].float()
        else:
            x_spk = d["x_spk"].float()

        mask = torch.zeros(self.crop_frames)
        mask[: min(T, self.crop_frames)] = 1.0

        return {
            "x_acoust": self._crop_or_pad(d["x_acoust"].float(), start),
            "x_content": self._crop_or_pad(d["x_content"].float(), start),
            "x_spk": x_spk,
            "mel": self._crop_or_pad(d["mel"].float(), start),
            "f0": self._crop_or_pad(d["f0"].float(), start),
            "energy": self._crop_or_pad(d["energy"].float(), start),
            "mask": mask,
            "style": rec.get("style", "unknown"),
            "speaker_id": rec.get("speaker_id", "unknown"),
        }
