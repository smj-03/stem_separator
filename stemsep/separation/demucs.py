from pathlib import Path

from demucs.apply import apply_model
from demucs.audio import convert_audio
from demucs.pretrained import get_model
import numpy as np
import torch

from stemsep.separation.audio import load_audio
from stemsep.separation.base import BaseSeparator, ProgressCallback, SeparationResult
from stemsep.separation.device import default_device


class DemucsSeparator(BaseSeparator):
    """Separacja pretrenowanym modelem Demucs (domyślnie htdemucs: 4 stemy, 44,1 kHz, stereo)."""

    def __init__(
        self,
        model_name: str = "htdemucs",
        device: str | None = None,
        shifts: int = 1,
        overlap: float = 0.25,
        progress: bool = False,
    ):
        self.name = model_name
        self.device = device or default_device()
        self.shifts = shifts
        self.overlap = overlap
        self.progress = progress
        self.model = get_model(model_name)
        self.model.eval()

    @property
    def stem_names(self) -> list[str]:
        return list(self.model.sources)

    @property
    def sample_rate(self) -> int:
        return self.model.samplerate

    def separate(
        self, input_path: Path, on_progress: ProgressCallback | None = None
    ) -> SeparationResult:
        wav = torch.from_numpy(
            load_audio(input_path, self.model.samplerate, self.model.audio_channels)
        )
        return self._separate_tensor(wav, on_progress)

    def separate_waveform(self, audio: np.ndarray, sample_rate: int) -> SeparationResult:
        wav = torch.as_tensor(audio, dtype=torch.float32)
        if wav.dim() == 1:
            wav = wav[None]
        wav = convert_audio(wav, sample_rate, self.model.samplerate, self.model.audio_channels)
        return self._separate_tensor(wav)

    def _separate_tensor(
        self, wav: torch.Tensor, on_progress: ProgressCallback | None = None
    ) -> SeparationResult:
        # Normalizacja jak w oficjalnym CLI Demucsa.
        # eps chroni przed dzieleniem przez 0, gdy wejście jest ciszą.
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        wav = (wav - mean) / std

        with torch.no_grad():
            sources = apply_model(
                self.model,
                wav[None],
                device=self.device,
                shifts=self.shifts,
                overlap=self.overlap,
                split=True,
                progress=self.progress,
                callback=_progress_callback(on_progress, wav.shape[-1], self.shifts),
            )[0]
        sources = sources * std + mean

        stems = {n: s.cpu().numpy() for n, s in zip(self.model.sources, sources)}
        return SeparationResult(stems=stems, sample_rate=self.model.samplerate)


def _progress_callback(on_progress: ProgressCallback | None, length: int, shifts: int):
    """Tłumaczy zdarzenia apply_model (po każdym segmencie utworu) na ułamek wykonanej pracy."""
    if on_progress is None:
        return None
    passes = max(shifts, 1)

    def callback(info: dict) -> None:
        if info["state"] != "end":
            return
        # Modele z "worka" (np. 4 w htdemucs_ft) i przesunięcia (shifts) liczą się po kolei,
        # a każde przejście idzie segmentami po utworze. segment_offset to początek segmentu,
        # więc wynik jest lekko zaniżony; 1.0 oznacza dopiero koniec całej separacji.
        segment = min(info["segment_offset"] / max(length, 1), 1.0)
        done = (info["model_idx_in_bag"] + (info["shift_idx"] + segment) / passes) / info["models"]
        on_progress(min(done, 1.0))

    return callback
