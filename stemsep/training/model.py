"""Architektury własnych modeli separacji wokalu i zapis/odczyt checkpointów.

Każdy model implementuje `BaseVocalModel` (strata w treningu + separacja fali audio),
dzięki czemu bazowy spektrogramowy U-Net można później podmienić na mocniejszą
architekturę (np. TFC-TDF / zespolony U-Net) bez zmian w datasetach, pętli treningowej
ani adapterze `CustomVocalSeparator`.
"""

from abc import ABC, abstractmethod
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

STEMS = ("vocals", "accompaniment")


def _gn_groups(channels: int) -> int:
    """Dobiera liczbę grup GroupNorm dzielącą liczbę kanałów (stabilne przy małym batchu)."""
    return math.gcd(8, channels) or 1


def _stft(
    wav: torch.Tensor,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor,
) -> torch.Tensor:
    """Liczy STFT dla tensora (..., próbki) w float32; na MPS wykonuje operację na CPU."""
    # MPS słabo obsługuje operacje na liczbach zespolonych (torch.stft/istft), więc przenosimy
    # tylko samą transformatę na CPU, zostawiając sieć neuronową na GPU Apple Silicon.
    orig_device = wav.device
    work_device = torch.device("cpu") if orig_device.type == "mps" else orig_device
    flat = wav.reshape(-1, wav.shape[-1]).to(device=work_device, dtype=torch.float32)
    win = window.to(device=work_device, dtype=torch.float32)
    with torch.amp.autocast(device_type=work_device.type, enabled=False):
        spec = torch.stft(
            flat,
            n_fft=n_fft,
            hop_length=hop_length,
            window=win,
            center=True,
            return_complex=True,
        )
    return spec.reshape(*wav.shape[:-1], spec.shape[-2], spec.shape[-1])


def _istft(
    spec: torch.Tensor,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor,
    length: int,
) -> torch.Tensor:
    """Odwrotne STFT dla tensora zespolonego (..., F, T) -> (..., length)."""
    orig_device = spec.device
    work_device = torch.device("cpu") if orig_device.type == "mps" else orig_device
    flat = spec.reshape(-1, spec.shape[-2], spec.shape[-1]).to(device=work_device)
    win = window.to(device=work_device, dtype=torch.float32)
    with torch.amp.autocast(device_type=work_device.type, enabled=False):
        wav = torch.istft(
            flat,
            n_fft=n_fft,
            hop_length=hop_length,
            window=win,
            center=True,
            length=length,
        )
    return wav.reshape(*spec.shape[:-2], length).to(orig_device)


class BaseVocalModel(nn.Module, ABC):
    """Wspólny kontrakt modeli 2-stemowych (wejście/wyjście w dziedzinie czasu)."""

    arch: str
    sample_rate: int

    @abstractmethod
    def config_dict(self) -> dict[str, int | float | str]:
        """Parametry konstruktora zapisywane w checkpoincie do odtworzenia architektury."""

    @abstractmethod
    def compute_loss(self, mix: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Liczy stratę dla miksu (B, 2, T) i referencji (B, 2, 2, T) [vocals, acc]."""

    @abstractmethod
    def separate(self, mix: torch.Tensor) -> torch.Tensor:
        """Separuje miks (B, 2, T) -> (B, 2, 2, T) [vocals, accompaniment]."""


class _EncoderBlock(nn.Module):
    """Blok enkodera 2D: redukcja rozmiaru 2x + druga konwolucja dla szerszego kontekstu."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_ch), out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_ch), out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DecoderBlock(nn.Module):
    """Blok dekodera 2D: upsampling 2x (k=4, s=2), połączenie skip i dwie konwolucje."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False)
        layers: list[nn.Module] = [
            nn.Conv2d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_ch), out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        layers.extend(
            [
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(_gn_groups(out_ch), out_ch),
                nn.ReLU(inplace=True),
            ]
        )
        self.refine = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.refine(torch.cat([self.up(x), skip], dim=1))


class VocalUNet(BaseVocalModel):
    """Spektrogramowy 2D U-Net przewidujący spójne maski (softmax) dla wokalu i akompaniamentu.

    Działa na spektrogramie amplitudowym (log1p(|STFT|)) z fazą z miksu. Suma masek wynosi 1,
    więc vocals + accompaniment odtwarza dokładnie sygnał wejściowy bez ubytków fazy.
    """

    arch = "unet"

    def __init__(
        self,
        *,
        sample_rate: int = 44100,
        n_fft: int = 2048,
        hop_length: int = 512,
        base_channels: int = 32,
        depth: int = 5,
        max_channels: int = 512,
        dropout: float = 0.2,
        log_loss_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.divisor = 2**depth
        freq_bins = n_fft // 2
        if freq_bins % self.divisor != 0:
            raise ValueError(
                f"n_fft // 2 ({freq_bins}) must be divisible by 2**depth ({self.divisor})"
            )

        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.base_channels = base_channels
        self.depth = depth
        self.max_channels = max_channels
        self.dropout = dropout
        self.log_loss_weight = log_loss_weight

        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

        channels = [min(base_channels * (2**i), max_channels) for i in range(depth)]
        self.encoders = nn.ModuleList(
            [_EncoderBlock(2 if i == 0 else channels[i - 1], channels[i]) for i in range(depth)]
        )
        self.decoders = nn.ModuleList(
            [
                _DecoderBlock(
                    channels[i + 1],
                    channels[i],
                    channels[i],
                    # Dropout tylko w dwóch najgłębszych poziomach ogranicza przeuczenie na 86 utworach
                    dropout=dropout if i >= depth - 3 else 0.0,
                )
                for i in range(depth - 2, -1, -1)
            ]
        )
        self.out_up = nn.ConvTranspose2d(
            channels[0], channels[0], kernel_size=4, stride=2, padding=1, bias=False
        )
        self.out_head = nn.Sequential(
            nn.Conv2d(channels[0] + 2, channels[0], kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(channels[0]), channels[0]),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels[0], 4, kernel_size=1),
        )

    def config_dict(self) -> dict[str, int | float | str]:
        return {
            "sample_rate": self.sample_rate,
            "n_fft": self.n_fft,
            "hop_length": self.hop_length,
            "base_channels": self.base_channels,
            "depth": self.depth,
            "max_channels": self.max_channels,
            "dropout": self.dropout,
            "log_loss_weight": self.log_loss_weight,
        }

    def predict_masks(self, mix_mag: torch.Tensor) -> torch.Tensor:
        """Zwraca miękkie maski (B, 2, 2, F, T) [stemy, kanały, częstotliwość, czas]."""
        # Odrzucamy pasmo Nyquista (22,05 kHz), żeby wysokość spektrogramu wynosiła 1024 = 2^10
        x0 = torch.log1p(mix_mag[:, :, :-1, :])
        orig_t = x0.shape[-1]
        pad_t = (-orig_t) % self.divisor
        if pad_t:
            x0 = F.pad(x0, (0, pad_t))

        skips: list[torch.Tensor] = []
        h = x0
        for idx, enc in enumerate(self.encoders):
            h = enc(h)
            if idx < self.depth - 1:
                skips.append(h)

        for dec, skip in zip(self.decoders, reversed(skips), strict=True):
            h = dec(h, skip)

        logits = self.out_head(torch.cat([self.out_up(h), x0], dim=1))
        logits = logits[..., :orig_t].reshape(mix_mag.shape[0], 2, 2, -1, orig_t)
        masks = torch.softmax(logits, dim=1)

        # Pasmo Nyquista przypisujemy akompaniamentowi (ludzki wokal nie ma tam energii)
        nyquist = torch.zeros(
            (mix_mag.shape[0], 2, 2, 1, orig_t), device=masks.device, dtype=masks.dtype
        )
        nyquist[:, 1] = 1.0
        return torch.cat([masks, nyquist], dim=-2)

    def compute_loss(self, mix: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """L1 na amplitudzie + L1 na log1p(amplitudy) w dziedzinie STFT."""
        device = mix.device
        # STFT liczymy bez gradientów: unikamy zespolonego autogradu (kluczowe na MPS i w AMP)
        with torch.no_grad():
            mix_mag = _stft(mix, self.n_fft, self.hop_length, self.window).abs().to(device)
            target_mag = _stft(target, self.n_fft, self.hop_length, self.window).abs().to(device)

        masks = self.predict_masks(mix_mag)
        pred_mag = masks * mix_mag.unsqueeze(1)
        l1 = F.l1_loss(pred_mag, target_mag)
        if self.log_loss_weight <= 0.0:
            return l1
        log_l1 = F.l1_loss(torch.log1p(pred_mag), torch.log1p(target_mag))
        return l1 + self.log_loss_weight * log_l1

    def separate(self, mix: torch.Tensor) -> torch.Tensor:
        """Separuje miks (B, 2, T) -> (B, 2, 2, T) [vocals, accompaniment]."""
        length = mix.shape[-1]
        mix_stft = _stft(mix, self.n_fft, self.hop_length, self.window)
        mix_mag = mix_stft.abs().to(mix.device)
        masks = self.predict_masks(mix_mag).to(device=mix_stft.device, dtype=mix_stft.real.dtype)
        est_stft = masks * mix_stft.unsqueeze(1)
        return _istft(est_stft, self.n_fft, self.hop_length, self.window, length=length).to(
            mix.device
        )


ARCHITECTURES: dict[str, type[BaseVocalModel]] = {
    "unet": VocalUNet,
}


def build_model(arch: str = "unet", **kwargs: Any) -> BaseVocalModel:
    """Tworzy model z rejestru ARCHITECTURES na podstawie nazwy i parametrów."""
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {arch!r}, choose from {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[arch](**kwargs)


def save_checkpoint(
    path: Path,
    model: BaseVocalModel,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    epoch: int = 0,
    best_val_loss: float = float("inf"),
) -> Path:
    """Atomowo zapisuje checkpoint (wyłącznie tensory i proste typy dla weights_only=True)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": model.arch,
        "model_config": model.config_dict(),
        "model_state": model.state_dict(),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
    return path


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[BaseVocalModel, dict[str, Any]]:
    """Odtwarza model i metadane z pliku checkpointu `.pt`."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["arch"], **ckpt["model_config"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    return model, ckpt
