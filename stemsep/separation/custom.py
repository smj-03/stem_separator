"""Backend separacji dla własnych modeli trenowanych w `stemsep.training` (checkpointy `.pt`)."""

from pathlib import Path

import numpy as np
import torch
import torchaudio

from stemsep.separation.audio import load_audio
from stemsep.separation.base import BaseSeparator, ProgressCallback, SeparationResult
from stemsep.separation.device import default_device
from stemsep.training.model import STEMS, load_checkpoint

DEFAULT_SEGMENT_S = 10.0
DEFAULT_OVERLAP_S = 1.0


def _checkpoint_model_name(path: Path) -> str:
    """Tworzy czytelną nazwę modelu do raportów CSV/wykresów na podstawie ścieżki checkpointu."""
    stem = path.stem
    if stem in ("best", "last") and path.parent.name:
        base = path.parent.name
    else:
        base = stem
    return base if base.startswith("custom") else f"custom-{base}"


def _prepare_stereo(wav: torch.Tensor, sample_rate: int, target_rate: int) -> torch.Tensor:
    """Normalizuje kształt do (1, 2, próbki) w float32 i dopasowuje częstotliwość próbkowania."""
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    wav = wav.to(dtype=torch.float32)
    if sample_rate != target_rate:
        wav = torchaudio.functional.resample(wav, sample_rate, target_rate)
    return wav.unsqueeze(0)


def _chunk_window(length: int, overlap: int, *, fade_in: bool, fade_out: bool) -> torch.Tensor:
    """Liniowe przenikanie na zakładkach; w środku okna waga wynosi 1.0."""
    win = torch.ones(length, dtype=torch.float32)
    if overlap > 0:
        ramp = torch.linspace(0.0, 1.0, overlap + 2)[1:-1]
        if fade_in:
            win[:overlap] = ramp
        if fade_out:
            win[-overlap:] = ramp.flip(0)
    return win


class CustomVocalSeparator(BaseSeparator):
    """Adapter `BaseSeparator` dla własnego checkpointu 2-stemowego (vocals, accompaniment)."""

    def __init__(
        self,
        checkpoint_path: Path,
        device: str | None = None,
        *,
        segment_s: float = DEFAULT_SEGMENT_S,
        overlap_s: float = DEFAULT_OVERLAP_S,
        name: str | None = None,
    ) -> None:
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Custom model checkpoint not found: {ckpt_path}")

        self.checkpoint_path = ckpt_path
        self.name = name or _checkpoint_model_name(ckpt_path)
        self.device = device or default_device()
        self.segment_s = segment_s
        self.overlap_s = overlap_s
        self.model, _ = load_checkpoint(ckpt_path, device=self.device)
        self.model.eval()

    @property
    def stem_names(self) -> list[str]:
        return list(STEMS)

    @property
    def sample_rate(self) -> int:
        return int(self.model.sample_rate)

    def separate(
        self, input_path: Path, on_progress: ProgressCallback | None = None
    ) -> SeparationResult:
        wav = torch.from_numpy(load_audio(input_path, self.sample_rate, channels=2))
        return self._separate_tensor(wav, self.sample_rate, on_progress)

    def separate_waveform(self, audio: np.ndarray, sample_rate: int) -> SeparationResult:
        return self._separate_tensor(torch.as_tensor(audio, dtype=torch.float32), sample_rate)

    @torch.no_grad()
    def _separate_tensor(
        self,
        wav: torch.Tensor,
        sample_rate: int,
        on_progress: ProgressCallback | None = None,
    ) -> SeparationResult:
        audio = _prepare_stereo(wav, sample_rate, self.sample_rate)
        total = audio.shape[-1]
        segment = round(self.segment_s * self.sample_rate)
        overlap = round(self.overlap_s * self.sample_rate)

        if segment <= 0 or total <= segment:
            est = self.model.separate(audio.to(self.device)).cpu()
            if on_progress is not None:
                on_progress(1.0)
        else:
            overlap = min(overlap, segment // 4)
            step = segment - overlap
            starts = list(range(0, total - segment, step))
            starts.append(total - segment)

            out = torch.zeros((1, len(STEMS), 2, total), dtype=torch.float32)
            weights = torch.zeros(total, dtype=torch.float32)
            for idx, start in enumerate(starts):
                end = start + segment
                chunk_est = self.model.separate(audio[..., start:end].to(self.device)).cpu()
                win = _chunk_window(segment, overlap, fade_in=start > 0, fade_out=end < total)
                out[..., start:end] += chunk_est * win
                weights[start:end] += win
                if on_progress is not None:
                    on_progress((idx + 1) / len(starts))
            est = out / weights.clamp_min(1e-8)

        stems = {stem: est[0, i].numpy() for i, stem in enumerate(STEMS)}
        return SeparationResult(stems=stems, sample_rate=self.sample_rate)
