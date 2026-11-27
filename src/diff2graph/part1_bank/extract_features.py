"""Stage 1A: Extract frozen WavLM-Base+ features + Mel/F0/Energy at 50 Hz from local Expresso parquets."""

import io
import json
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from scipy.signal import resample_poly
from tqdm import tqdm

PARQUET_DIR = Path("data/expresso")
OUT_DIR = Path("data/features/expresso")
FEAT_DIR = OUT_DIR / "pt"
DEVICE = "cuda"

SR = 16000
HOP = 320      # 20 ms -> 50 Hz (matches WavLM)
N_FFT = 1024
N_MELS = 80
MIN_SEC = 0.8
MAX_SEC = 12.0


def to_16k_mono(raw_bytes: bytes) -> np.ndarray:
    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != SR:
        gcd = int(np.gcd(sr, SR))
        wav = resample_poly(wav, SR // gcd, sr // gcd).astype(np.float32)
    return wav


@torch.inference_mode()
def main():
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    shards = sorted(PARQUET_DIR.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No .parquet files found in {PARQUET_DIR}")

    wavlm = torchaudio.pipelines.WAVLM_BASE_PLUS.get_model().to(DEVICE).eval()
    mel_fn = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR, n_fft=N_FFT, win_length=N_FFT, hop_length=HOP,
        f_min=40.0, f_max=7600.0, n_mels=N_MELS, power=1.0, center=True,
    )

    kept = 0
    with (OUT_DIR / "manifest.jsonl").open("w", encoding="utf-8") as f_out:
        for shard in shards:
            rows = pq.read_table(shard).to_pylist()
            for idx, row in enumerate(tqdm(rows, desc=shard.stem)):
                clip_id = str(row.get("id", f"{shard.stem}_{idx:05d}")).replace("/", "_").replace("\\", "_")
                out_pt = FEAT_DIR / f"{clip_id}.pt"

                if out_pt.exists():
                    T = torch.load(out_pt, map_location="cpu", weights_only=True)["mel"].shape[0]
                else:
                    wav = to_16k_mono(row["audio"]["bytes"])
                    dur = len(wav) / SR
                    if dur < MIN_SEC or dur > MAX_SEC:
                        continue
                    peak = float(np.max(np.abs(wav)))
                    if peak < 1e-4:
                        continue
                    if peak > 0.99:
                        wav = wav * (0.99 / peak)

                    # 1. Mel, F0, Energy at 50 Hz
                    mel = mel_fn(torch.from_numpy(wav).unsqueeze(0)).squeeze(0).T
                    log_mel = torch.log(mel.clamp(min=1e-5))

                    rms = librosa.feature.rms(y=wav, frame_length=N_FFT, hop_length=HOP, center=True)[0]
                    log_energy = torch.from_numpy(np.log(np.maximum(rms, 1e-5)).astype(np.float32)).unsqueeze(-1)

                    f0 = librosa.yin(wav, fmin=50.0, fmax=600.0, sr=SR, frame_length=N_FFT, hop_length=HOP, center=True)
                    log_f0 = torch.from_numpy(((np.log(np.clip(f0, 50.0, 600.0)) - np.log(150.0)) / 0.5).astype(np.float32)).unsqueeze(-1)

                    # 2. Frozen WavLM layers
                    w = torch.from_numpy(wav).unsqueeze(0).to(DEVICE)
                    w = (w - w.mean(dim=-1, keepdim=True)) / (w.std(dim=-1, keepdim=True) + 1e-6)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        hs, _ = wavlm.extract_features(w)
                        x_acoust = torch.stack(hs[0:6]).mean(0).squeeze(0)       # layers 1..6: breath, pause, tone
                        x_content = torch.stack(hs[10:12]).mean(0).squeeze(0)    # layers 11..12: phonetics/content
                        x_spk = torch.stack(hs[0:4]).mean(0).squeeze(0).mean(0)  # layers 1..4 pooled: speaker timbre

                    T = min(len(x_acoust), len(log_mel), len(log_f0), len(log_energy))
                    if T < 16:
                        continue

                    torch.save({
                        "x_acoust": x_acoust[:T].cpu().half(),
                        "x_content": x_content[:T].cpu().half(),
                        "x_spk": x_spk.cpu().half(),
                        "mel": log_mel[:T].half(),
                        "f0": log_f0[:T].half(),
                        "energy": log_energy[:T].half(),
                    }, out_pt)

                rec = {
                    "id": clip_id,
                    "speaker_id": str(row.get("speaker_id", "unknown")),
                    "style": str(row.get("style", "default")),
                    "text": str(row.get("text", "")),
                    "feat_path": out_pt.as_posix(),
                    "num_frames": int(T),
                }
                f_out.write(json.dumps(rec) + "\n")
                kept += 1

    print(f"Done! {kept} clips extracted -> {OUT_DIR / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
