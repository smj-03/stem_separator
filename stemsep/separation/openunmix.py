"""Backend Open-Unmix (Stöter i in., 2019): sieć BiLSTM na spektrogramie z filtrem Wienera.

W odróżnieniu od Demucsa, który działa bezpośrednio na fali dźwiękowej, Open-Unmix
przewiduje maskę na spektrogramie (STFT) dla każdego stemu osobno. Długie utwory są dzielone
na nakładające się okna, żeby nie przekroczyć pamięci GPU.
"""

from pathlib import Path

import numpy as np
import openunmix
from openunmix.utils import preprocess
import torch

from stemsep.separation import OPENUNMIX_MODELS
from stemsep.separation.audio import load_audio
from stemsep.separation.base import BaseSeparator, ProgressCallback, SeparationResult
from stemsep.separation.device import default_device

# Dostępne pretrenowane warianty (wspólna lista nazw w stemsep.separation.OPENUNMIX_MODELS):
# - umxhq: trenowany na MUSDB18-HQ (oficjalny model bazowy dla tego zbioru)
# - umx:   trenowany na MUSDB18 (wersja skompresowana)
# - umxl:  większy, trenowany na ~400 h prywatnych danych (licencja CC BY-NC-SA 4.0)
MODELS = {name: getattr(openunmix, name) for name in OPENUNMIX_MODELS}

# Długość pojedynczego fragmentu i zakładki przy dzieleniu długich utworów
DEFAULT_SEGMENT_S = 60.0
DEFAULT_OVERLAP_S = 2.0


class OpenUnmixSeparator(BaseSeparator):
    """Separacja pretrenowanym modelem Open-Unmix (4 stemy, 44,1 kHz, stereo)."""

    def __init__(
        self,
        model_name: str = "umxhq",
        device: str | None = None,
        niter: int = 1,
        segment_s: float = DEFAULT_SEGMENT_S,
        overlap_s: float = DEFAULT_OVERLAP_S,
    ):
        if model_name not in MODELS:
            raise ValueError(
                f"Unknown Open-Unmix model {model_name!r}, choose from {list(MODELS)}"
            )
        self.name = model_name
        self.device = device or default_device()
        self.segment_s = segment_s
        self.overlap_s = overlap_s
        # niter: liczba iteracji filtru Wienera (post-processing); 1 to ustawienie domyślne autorów
        self.model = MODELS[model_name](niter=niter, device=self.device)
        self.model.freeze()

    @property
    def stem_names(self) -> list[str]:
        return list(self.model.target_models)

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

    def _separate_tensor(
        self,
        wav: torch.Tensor,
        sample_rate: int,
        on_progress: ProgressCallback | None = None,
    ) -> SeparationResult:
        # preprocess z Open-Unmix: dodaje wymiar batcha, zamienia mono na stereo
        # i resampluje do częstotliwości modelu -> kształt (1, 2, próbki)
        audio = preprocess(wav, sample_rate, self.sample_rate)
        estimates = _separate_chunked(
            self.model,
            audio,
            self.device,
            segment=round(self.segment_s * self.sample_rate),
            overlap=round(self.overlap_s * self.sample_rate),
            on_progress=on_progress,
        )

        # to_dict: nazwa stemu -> tensor (1, kanały, próbki); usuwamy wymiar batcha
        stems = {name: est[0].cpu().numpy() for name, est in self.model.to_dict(estimates).items()}
        return SeparationResult(stems=stems, sample_rate=self.sample_rate)


def _separate_chunked(
    model,
    audio: torch.Tensor,
    device: str,
    segment: int,
    overlap: int,
    on_progress: ProgressCallback | None = None,
) -> torch.Tensor:
    """Separuje tensor (1, kanały, próbki) w nakładających się oknach (overlap-add)."""
    total = audio.shape[-1]
    if segment <= 0 or total <= segment:
        with torch.no_grad():
            estimates = model(audio.to(device)).cpu()
        if on_progress is not None:
            on_progress(1.0)
        return estimates

    overlap = min(overlap, segment // 4)
    step = segment - overlap
    # Końcowe okno cofamy, żeby miało pełną długość segmentu (stabilniejszy STFT i Wiener)
    starts = list(range(0, total - segment, step))
    starts.append(total - segment)

    out: torch.Tensor | None = None
    weights = torch.zeros(total, dtype=audio.dtype)
    for idx, start in enumerate(starts):
        end = start + segment
        with torch.no_grad():
            chunk_est = model(audio[..., start:end].to(device)).cpu()
        if out is None:
            out = torch.zeros((*chunk_est.shape[:-1], total), dtype=chunk_est.dtype)

        win = _chunk_window(segment, overlap, fade_in=start > 0, fade_out=end < total)
        out[..., start:end] += chunk_est * win
        weights[start:end] += win
        if on_progress is not None:
            on_progress((idx + 1) / len(starts))

    assert out is not None
    return out / weights.clamp_min(1e-8)


def _chunk_window(length: int, overlap: int, *, fade_in: bool, fade_out: bool) -> torch.Tensor:
    """Liniowe przenikanie na zakładkach; w środku waga 1.0."""
    win = torch.ones(length, dtype=torch.float32)
    if overlap > 0:
        ramp = torch.linspace(0.0, 1.0, overlap + 2)[1:-1]
        if fade_in:
            win[:overlap] = ramp
        if fade_out:
            win[-overlap:] = ramp.flip(0)
    return win
