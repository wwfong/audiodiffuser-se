# AudioDiffuser-SE

Speech enhancement on VoiceBank-DEMAND using a Diffusion Transformer (DiT) backbone trained with rectified flow on complex spectrograms. Built on top of [gzhu06/AudioDiffuser](https://github.com/gzhu06/AudioDiffuser), which provides the diffusion components, samplers, and Hydra+Lightning scaffolding for unconditional speech generation.

## What this adds

The upstream repository ships an unconditional generation pipeline for SC09 spoken digits. This fork extends it into a complete speech enhancement system:

- **VoiceBank-DEMAND datamodule** — loads paired noisy/clean clips, resamples 48 kHz to 16 kHz on the fly, deterministic train/val split.
- **Channel-concatenation conditioning** — the noisy complex spectrogram is stacked on the input channel dimension so a 4-channel DiT predicts the clean spectrogram conditioned on the noisy one. Follows the SGMSE / StoRM design.
- **Speech enhancement LightningModule** — wires the existing ReFlow objective, DiT backbone, and STFT pipeline together with a small conditioning wrapper around the backbone.
- **Standard evaluation metrics** — PESQ (wide-band), ESTOI, SI-SDR, and DNSMOS (SIG / BAK / OVRL / p808) computed in `test_step` via torchmetrics.
- **Experiment + data + model Hydra configs** — drop-in `experiment=voicebank/reflowdit_complex_voicebank_se.yaml`.
- **VoiceBank download script** — one-shot fetch + extract to a configurable directory.

## Quick start

```bash
# 1. install dependencies
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate

# 2. download VoiceBank-DEMAND (~12 GB, ~30 min)
bash scripts/voicebank_download.sh data/voicebank

# 3. train
python src/train.py \
  experiment=voicebank/reflowdit_complex_voicebank_se.yaml \
  paths.root_dir=$(pwd) \
  paths.data_dir=$(pwd)/data

# 4. evaluate a checkpoint (logs PESQ / ESTOI / SI-SDR / DNSMOS)
python src/eval.py \
  experiment=voicebank/reflowdit_complex_voicebank_se.yaml \
  paths.root_dir=$(pwd) \
  paths.data_dir=$(pwd)/data \
  ckpt_path=/path/to/checkpoint.ckpt
```

The upstream `paths/default.yaml` is hard-coded to a non-portable directory; the `paths.root_dir` and `paths.data_dir` overrides above work around that until a proper fix lands.

## Pipeline

```
noisy.wav (48 kHz)
        └── resample → 16 kHz, 2.048 s crop/pad
            └── STFT (n_fft=510, hop=128, center=True)
                ├── noisy_spec  ──┐
                └── clean_spec ─┐ │  channel concat (in_channels=4)
                                ▼ ▼
                              DiT (12 layers, hidden=512, patches=8×8)
                                │  (slice output to 2 channels)
                                ▼
                              v_pred  ──► ReFlow loss
```

At inference, the sampler starts from pure noise on the 2 "clean" channels with the noisy spectrogram frozen on the conditioning channels at every step.

## Files added on top of upstream

| Path | Purpose |
|---|---|
| `src/data/voicebank_datamodule.py` | VoiceBank-DEMAND paired loader |
| `src/models/se_complex_module.py` | Enhancement LightningModule + metric block |
| `configs/data/voicebank.yaml` | Datamodule config |
| `configs/model/se_reflow_complex.yaml` | Enhancement model defaults |
| `configs/experiment/voicebank/reflowdit_complex_voicebank_se.yaml` | Top-level experiment |
| `scripts/voicebank_download.sh` | VoiceBank fetch + extract |

See [`ATTRIBUTION.md`](ATTRIBUTION.md) for the upstream commit this is based on and [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) for the original project's documentation.

## License

MIT — inherited from upstream. See [`LICENSE`](LICENSE).
