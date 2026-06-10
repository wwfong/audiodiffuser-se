from typing import Any, Optional
import os

import torch
import torchaudio
from pytorch_lightning import LightningModule
from torchmetrics import MeanMetric, MinMetric
from torchmetrics.audio import (
    PerceptualEvaluationSpeechQuality,
    ScaleInvariantSignalDistortionRatio,
    ShortTimeObjectiveIntelligibility,
)

try:
    from torchmetrics.audio import DeepNoiseSuppressionMeanOpinionScore
    _HAS_DNSMOS = True
except ImportError:
    _HAS_DNSMOS = False

from .utils import spec_back, spec_fwd


class _CondNet(torch.nn.Module):
    """Wraps a backbone so the sampler sees a single-arg net while we channel-concat
    the noisy spectrogram condition on every forward pass.

    The sampler does net(x, t, **kwargs); we splice cond_spec into the channel dim
    here so the backbone receives a 4-channel input (2 noisy + 2 target).
    """

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net
        self.cond_spec: Optional[torch.Tensor] = None

    def set_cond(self, cond_spec: torch.Tensor):
        self.cond_spec = cond_spec

    def forward(self, x: torch.Tensor, t: torch.Tensor, **kwargs):
        assert self.cond_spec is not None, "set_cond(...) must be called before sampling"
        in_ch = x.shape[1]
        x_in = torch.cat([x, self.cond_spec], dim=1)
        out = self.net(x_in, t, **kwargs)
        return out[:, :in_ch]


class SEComplexModule(LightningModule):
    """Speech enhancement LightningModule using complex-spectrogram diffusion / flow.

    Conditioning: channel concatenation. The noisy complex spectrogram is stacked
    on the input channel dim, so the backbone must be built with in_channels=4
    (2 clean real/imag + 2 noisy real/imag).
    """

    def __init__(
        self,
        spec_abs_exponent: float,
        spec_factor: float,
        net: torch.nn.Module,
        noise_scheduler: torch.nn.Module,
        noise_distribution: torch.nn.Module,
        sampler: torch.nn.Module,
        diffusion: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        audio_sample_rate: int,
        hop_length: int,
        n_fft: int,
        center: bool = True,
        save_test_audio: bool = False,
    ):
        super().__init__()

        self.spec_abs_exponent = spec_abs_exponent
        self.spec_factor = spec_factor
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.center = center
        self.stft_args = dict(n_fft=n_fft, hop_length=hop_length, center=center)
        self.window = torch.hann_window(n_fft, periodic=True)

        self.optimizer = optimizer
        self.scheduler = scheduler

        self.net = net
        self.cond_net = _CondNet(net)
        self.diffusion = diffusion
        self.noise_distribution = noise_distribution
        self.noise_scheduler = noise_scheduler()
        self.sampler = sampler
        self.audio_sample_rate = audio_sample_rate
        self.save_test_audio = save_test_audio

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.val_loss_best = MinMetric()

        # PESQ is wide-band at 16 kHz; STOI extended=True gives ESTOI.
        self.pesq = PerceptualEvaluationSpeechQuality(audio_sample_rate, "wb")
        self.estoi = ShortTimeObjectiveIntelligibility(audio_sample_rate, extended=True)
        self.sisdr = ScaleInvariantSignalDistortionRatio()
        if _HAS_DNSMOS:
            self.dnsmos = DeepNoiseSuppressionMeanOpinionScore(
                fs=audio_sample_rate, personalized=False
            )
        else:
            self.dnsmos = None

    def _stft_to_channels(self, wav: torch.Tensor) -> torch.Tensor:
        window = self.window.to(wav.device)
        spec = torch.stft(wav, window=window, normalized=True, return_complex=True, **self.stft_args)
        spec = spec_fwd(spec, spec_abs_exponent=self.spec_abs_exponent, spec_factor=self.spec_factor)
        spec = spec.unsqueeze(1)
        return torch.cat([spec.real, spec.imag], dim=1)

    def _channels_to_wav(self, ch_spec: torch.Tensor) -> torch.Tensor:
        pcomplex = torch.permute(ch_spec, (0, 2, 3, 1)).contiguous()
        complex_spec = torch.view_as_complex(pcomplex)[:, None, :, :]
        complex_spec = spec_back(
            complex_spec,
            spec_abs_exponent=self.spec_abs_exponent,
            spec_factor=self.spec_factor,
        )
        wav = torch.istft(
            complex_spec.squeeze(1),
            window=self.window.to(ch_spec.device),
            normalized=True,
            **self.stft_args,
        )
        return wav

    def forward(self, batch: dict) -> torch.Tensor:
        dtype = next(self.net.parameters()).dtype
        clean = batch["clean"].to(dtype)
        noisy = batch["noisy"].to(dtype)

        clean_spec = self._stft_to_channels(clean)
        noisy_spec = self._stft_to_channels(noisy)
        net_in = torch.cat([clean_spec, noisy_spec], dim=1)

        sigmas = self.noise_distribution(num_samples=clean_spec.shape[0], device=clean_spec.device)

        # The diffusion module expects to call net(x, t). We need net to see net_in
        # (4 channels) but the diffusion ops happen on clean_spec only. So we route
        # the noisy half in via a wrapper that prepends it at forward time.
        self.cond_net.set_cond(noisy_spec)
        loss = self.diffusion(clean_spec, self.cond_net, sigmas=sigmas)
        return loss.mean()

    @torch.no_grad()
    def enhance(self, noisy: torch.Tensor) -> torch.Tensor:
        """Run the sampler conditioned on noisy waveform, return enhanced waveform."""
        noisy_spec = self._stft_to_channels(noisy)
        self.cond_net.set_cond(noisy_spec)
        init_noise = torch.randn_like(noisy_spec)
        enhanced_spec = self.sampler(
            init_noise,
            fn=self.diffusion.denoise_fn,
            net=self.cond_net,
            sigmas=self.noise_scheduler.to(noisy.device),
        )
        return self._channels_to_wav(enhanced_spec)

    def training_step(self, batch: Any, batch_idx: int):
        loss = self.forward(batch)
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        return {"loss": loss}

    @torch.no_grad()
    def validation_step(self, batch: Any, batch_idx: int):
        loss = self.forward(batch)
        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        return {"loss": loss}

    @torch.no_grad()
    def on_validation_epoch_end(self):
        self.val_loss_best(self.val_loss.compute())
        self.log("val/loss_best", self.val_loss_best.compute(), prog_bar=True, sync_dist=True)

    @torch.no_grad()
    def test_step(self, batch: Any, batch_idx: int):
        clean = batch["clean"]
        noisy = batch["noisy"]
        enhanced = self.enhance(noisy)

        # Length alignment: STFT round-trip can return ±1 sample.
        n = min(enhanced.shape[-1], clean.shape[-1])
        enhanced = enhanced[..., :n]
        clean = clean[..., :n]

        # Intrusive metrics
        try:
            self.log("test/pesq", self.pesq(enhanced, clean), on_step=False, on_epoch=True, sync_dist=True)
        except Exception:
            # PESQ can throw on silent frames; skip rather than poison the average.
            pass
        self.log("test/estoi", self.estoi(enhanced, clean), on_step=False, on_epoch=True, sync_dist=True)
        self.log("test/sisdr", self.sisdr(enhanced, clean), on_step=False, on_epoch=True, sync_dist=True)

        # Non-intrusive metric (DNSMOS)
        if self.dnsmos is not None:
            scores = self.dnsmos(enhanced)
            self.log("test/dnsmos_p808", scores[..., 0].mean(), on_step=False, on_epoch=True, sync_dist=True)
            self.log("test/dnsmos_sig", scores[..., 1].mean(), on_step=False, on_epoch=True, sync_dist=True)
            self.log("test/dnsmos_bak", scores[..., 2].mean(), on_step=False, on_epoch=True, sync_dist=True)
            self.log("test/dnsmos_ovrl", scores[..., 3].mean(), on_step=False, on_epoch=True, sync_dist=True)

        if self.save_test_audio and self.trainer.is_global_zero:
            out_dir = os.path.join(self.logger.save_dir, "enhanced")
            os.makedirs(out_dir, exist_ok=True)
            for i, name in enumerate(batch.get("filename", [])):
                torchaudio.save(
                    os.path.join(out_dir, name),
                    enhanced[i].unsqueeze(0).cpu(),
                    self.audio_sample_rate,
                    bits_per_sample=16,
                )

    def configure_optimizers(self):
        optimizer = self.optimizer(params=self.parameters())
        if self.scheduler is not None:
            scheduler = self.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}
