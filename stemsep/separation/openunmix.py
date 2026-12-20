"""Backend Open-Unmix (Stöter i in., 2019): sieć BiLSTM na spektrogramie z filtrem Wienera.

W odróżnieniu od Demucsa, który działa bezpośrednio na fali dźwiękowej, Open-Unmix
przewiduje maskę na spektrogramie (STFT) dla każdego stemu osobno.
"""

from pathlib import Path

from demucs.audio import AudioFile
import numpy as np
import openunmix
from openunmix.utils import preprocess
import torch

from stemsep.separation.base import BaseSeparator, ProgressCallback, SeparationResult
from stemsep.separation.device import default_device

# Dostępne pretrenowane warianty:
# - umxhq: trenowany na MUSDB18-HQ (oficjalny model bazowy dla tego zbioru)
# - umx:   trenowany na MUSDB18 (wersja skompresowana)
# - umxl:  większy, trenowany na ~400 h prywatnych danych (licencja CC BY-NC-SA 4.0)
MODELS = {
    "umxhq": openunmix.umxhq,
    "umx": openunmix.umx,
    "umxl": openunmix.umxl,
}


class OpenUnmixSeparator(BaseSeparator):
    """Separacja pretrenowanym modelem Open-Unmix (4 stemy, 44,1 kHz, stereo)."""

    def __init__(self, model_name: str = "umxhq", device: str | None = None, niter: int = 1):
        if model_name not in MODELS:
            raise ValueError(
                f"Unknown Open-Unmix model {model_name!r}, choose from {list(MODELS)}"
            )
        self.name = model_name
        self.device = device or default_device()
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
        # Open-Unmix przetwarza cały utwór jednym przebiegiem sieci, więc nie raportuje postępu.
        # Dekodowanie przez ffmpeg (jak w Demucsie), od razu w częstotliwości modelu i w stereo
        wav = AudioFile(input_path).read(streams=0, samplerate=self.sample_rate, channels=2)
        return self._separate_tensor(wav, self.sample_rate)

    def separate_waveform(self, audio: np.ndarray, sample_rate: int) -> SeparationResult:
        return self._separate_tensor(torch.as_tensor(audio, dtype=torch.float32), sample_rate)

    def _separate_tensor(self, wav: torch.Tensor, sample_rate: int) -> SeparationResult:
        # preprocess z Open-Unmix: dodaje wymiar batcha, zamienia mono na stereo
        # i resampluje do częstotliwości modelu -> kształt (1, 2, próbki)
        audio = preprocess(wav, sample_rate, self.sample_rate).to(self.device)

        with torch.no_grad():
            estimates = self.model(audio)

        # to_dict: nazwa stemu -> tensor (1, kanały, próbki); usuwamy wymiar batcha
        stems = {name: est[0].cpu().numpy() for name, est in self.model.to_dict(estimates).items()}
        return SeparationResult(stems=stems, sample_rate=self.sample_rate)
