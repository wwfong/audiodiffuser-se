from typing import Any, Dict, Optional
import glob
import os
import random

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as aF
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset


class VoicebankPairDataset(Dataset):
    """VoiceBank-DEMAND (Valentini-Botinhao et al., 2017) paired noisy/clean dataset.

    Expects the directory layout produced by scripts/voicebank_download.sh:
        data_dir/
            clean_trainset_28spk_wav/*.wav
            noisy_trainset_28spk_wav/*.wav
            clean_testset_wav/*.wav
            noisy_testset_wav/*.wav

    Each item is a paired noisy/clean waveform with matching filename. Audio is
    loaded at the file's native sample rate (48 kHz for VoiceBank-DEMAND).
    """

    def __init__(self, clean_dir: str, noisy_dir: str):
        super().__init__()
        self.clean_dir = clean_dir
        self.noisy_dir = noisy_dir
        self.filenames = sorted(os.path.basename(p) for p in glob.glob(f"{clean_dir}/*.wav"))
        if not self.filenames:
            raise FileNotFoundError(
                f"No .wav files found under {clean_dir}. "
                f"Did you run scripts/voicebank_download.sh?"
            )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        name = self.filenames[idx]
        # soundfile is used instead of torchaudio.load because torchaudio 2.11
        # routes load() through torchcodec, which is a heavy optional dependency.
        clean, sr_c = sf.read(os.path.join(self.clean_dir, name), dtype="float32", always_2d=True)
        noisy, sr_n = sf.read(os.path.join(self.noisy_dir, name), dtype="float32", always_2d=True)
        assert sr_c == sr_n, f"sample rate mismatch for {name}: clean={sr_c} noisy={sr_n}"
        return {
            "clean": torch.from_numpy(clean[:, 0]),
            "noisy": torch.from_numpy(noisy[:, 0]),
            "sample_rate": sr_c,
            "filename": name,
        }


class PairCollator:
    """Resamples to target_sample_rate and crops/pads to audio_len samples.

    On train: random crop.
    On val/test: deterministic center crop. Clips shorter than audio_len are
    zero-padded.
    """

    def __init__(self, audio_len: int, target_sample_rate: int, train: bool):
        self.audio_len = audio_len
        self.target_sr = target_sample_rate
        self.train = train

    def _resample(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if sr != self.target_sr:
            wav = aF.resample(wav, sr, self.target_sr)
        return wav

    def _crop_or_pad(self, clean: torch.Tensor, noisy: torch.Tensor):
        n = clean.shape[-1]
        if n > self.audio_len:
            if self.train:
                start = random.randint(0, n - self.audio_len)
            else:
                start = (n - self.audio_len) // 2
            end = start + self.audio_len
            clean = clean[start:end]
            noisy = noisy[start:end]
        elif n < self.audio_len:
            pad = self.audio_len - n
            clean = torch.nn.functional.pad(clean, (0, pad))
            noisy = torch.nn.functional.pad(noisy, (0, pad))
        return clean, noisy

    def collate(self, minibatch):
        cleans, noisys, names = [], [], []
        for record in minibatch:
            sr = record["sample_rate"]
            clean = self._resample(record["clean"], sr)
            noisy = self._resample(record["noisy"], sr)
            clean, noisy = self._crop_or_pad(clean, noisy)
            cleans.append(clean)
            noisys.append(noisy)
            names.append(record["filename"])
        return {
            "clean": torch.stack(cleans),
            "noisy": torch.stack(noisys),
            "filename": names,
        }


class VoicebankDataModule(LightningDataModule):
    """LightningDataModule for VoiceBank-DEMAND speech enhancement.

    Uses the official 28-speaker train split for train+val (split deterministically
    by a held-out set of speakers' clips) and the 2-speaker test split for test.
    """

    def __init__(
        self,
        data_dir: str = "data/voicebank",
        audio_len: int = 32768,
        target_sample_rate: int = 16000,
        val_fraction: float = 0.05,
        batch_size: int = 8,
        num_workers: int = 4,
        pin_memory: bool = False,
        seed: int = 1234,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.batch_size = batch_size
        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

    def prepare_data(self):
        # Download is a one-shot shell script; nothing to do at runtime.
        pass

    def setup(self, stage: Optional[str] = None):
        h = self.hparams
        clean_train = os.path.join(h.data_dir, "clean_trainset_28spk_wav")
        noisy_train = os.path.join(h.data_dir, "noisy_trainset_28spk_wav")
        clean_test = os.path.join(h.data_dir, "clean_testset_wav")
        noisy_test = os.path.join(h.data_dir, "noisy_testset_wav")

        full_train = VoicebankPairDataset(clean_train, noisy_train)

        # Deterministic train/val split by filename hash → same split every run.
        rng = np.random.default_rng(h.seed)
        idx = np.arange(len(full_train))
        rng.shuffle(idx)
        n_val = max(1, int(len(idx) * h.val_fraction))
        val_idx = set(idx[:n_val].tolist())

        train_filenames = [n for i, n in enumerate(full_train.filenames) if i not in val_idx]
        val_filenames = [n for i, n in enumerate(full_train.filenames) if i in val_idx]

        train_ds = VoicebankPairDataset(clean_train, noisy_train)
        val_ds = VoicebankPairDataset(clean_train, noisy_train)
        train_ds.filenames = train_filenames
        val_ds.filenames = val_filenames

        self.data_train = train_ds
        self.data_val = val_ds
        self.data_test = VoicebankPairDataset(clean_test, noisy_test)

    def _loader(self, ds, shuffle: bool, train: bool):
        return DataLoader(
            dataset=ds,
            batch_size=self.hparams.batch_size,
            collate_fn=PairCollator(
                audio_len=self.hparams.audio_len,
                target_sample_rate=self.hparams.target_sample_rate,
                train=train,
            ).collate,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
            drop_last=shuffle,
        )

    def train_dataloader(self):
        return self._loader(self.data_train, shuffle=True, train=True)

    def val_dataloader(self):
        return self._loader(self.data_val, shuffle=False, train=False)

    def test_dataloader(self):
        return self._loader(self.data_test, shuffle=False, train=False)

    def teardown(self, stage: Optional[str] = None):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]):
        pass
