"""Backend KUIELab MDX-Net (Kim i in., 2021): 4 sieci TFC-TDF U-Net w formacie ONNX.

Każdy z czterech stemów (drums, bass, other, vocals) ma własny model ONNX działający
na spektrogramie STFT o parametrach dobranych do danego instrumentu (n_fft: 4096 dla
perkusji, 6144 dla wokalu, 8192 dla pozostałych, 16384 dla basu). Dostępne są dwa
warianty z konkursu Music Demixing Challenge 2021:
- mdx-a (Leaderboard A): trenowany wyłącznie na MUSDB18-HQ,
- mdx-b (Leaderboard B): trenowany z dodatkowymi danymi.
"""

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import tempfile
import urllib.error
import urllib.request

import numpy as np
import onnxruntime as ort
import torch
import torchaudio.functional as TAF

from stemsep.separation.audio import load_audio
from stemsep.separation.base import BaseSeparator, ProgressCallback, SeparationResult
from stemsep.separation.device import default_device

log = logging.getLogger(__name__)

# Parametry wspólne dla wszystkich modeli KUIELab MDX-Net
SAMPLE_RATE = 44100
HOP_LENGTH = 1024
DIM_F = 2048

# Wagi trzymamy w cache użytkownika, a nie w repozytorium (analogicznie do Demucsa i Spleetera)
MODEL_CACHE = Path.home() / ".cache" / "mdxnet"
WEIGHTS_BASE_URL = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models"
DOWNLOAD_TIMEOUT_S = 120
DOWNLOAD_CHUNK_BYTES = 1024 * 1024


class MdxSeparatorError(RuntimeError):
    """Błąd pobierania lub weryfikacji wag modelu MDX-Net."""


@dataclass(frozen=True)
class _StemSpec:
    """Konfiguracja STFT i sumy kontrolnej pojedynczego modelu ONNX KUIELab."""

    stem: str
    filename: str
    n_fft: int
    dim_t: int
    sha256: str
    dim_f: int = DIM_F
    hop_length: int = HOP_LENGTH

    @property
    def n_bins(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def trim(self) -> int:
        # Odrzucamy brzegi okna STFT z obu stron fragmentu, tak jak w oryginalnym predict.py
        return self.n_fft // 2

    @property
    def chunk_size(self) -> int:
        # Przy center=True liczba ramek STFT wynosi 1 + chunk_size // hop_length == dim_t
        return self.hop_length * (self.dim_t - 1)

    @property
    def gen_size(self) -> int:
        return self.chunk_size - 2 * self.trim


# Oficjalne modele KUIELab z MDX Challenge 2021 (kolejność stemów zgodna z catalog.FOUR_STEMS).
# Wymiary wejściowe [batch, 4, 2048, dim_t] i sumy SHA-256 zweryfikowane dla wydania UVR.
VARIANTS: dict[str, tuple[_StemSpec, ...]] = {
    "mdx-a": (
        _StemSpec(
            stem="drums",
            filename="kuielab_a_drums.onnx",
            n_fft=4096,
            dim_t=512,
            sha256="40f586b7091934dd6f5563f0cba8f14bad57ce88440da1098bf388ea716c2901",
        ),
        _StemSpec(
            stem="bass",
            filename="kuielab_a_bass.onnx",
            n_fft=16384,
            dim_t=512,
            sha256="0c3e77b9963185b1ea6bb46a4b8924137d9370fc1ccdefec7b1b416ef550dcaa",
        ),
        _StemSpec(
            stem="other",
            filename="kuielab_a_other.onnx",
            n_fft=8192,
            dim_t=512,
            sha256="7b67a1dcb5f232153528c59960b4c7bf8dc736b8114de360af0e719633f53358",
        ),
        _StemSpec(
            stem="vocals",
            filename="kuielab_a_vocals.onnx",
            n_fft=6144,
            dim_t=512,
            sha256="daba83c2ee1afee9139766ad64c9b6808d6b6f092fff04bed3338be50baac721",
        ),
    ),
    "mdx-b": (
        _StemSpec(
            stem="drums",
            filename="kuielab_b_drums.onnx",
            n_fft=4096,
            dim_t=128,
            sha256="a6fecee758059b33ed99f6dabba297439b3e7cacfac4b1097bd324aff8052208",
        ),
        _StemSpec(
            stem="bass",
            filename="kuielab_b_bass.onnx",
            n_fft=16384,
            dim_t=256,
            sha256="b4b7080fe501d0bece62076c5d4eda4d6590c5207ed78ec84a57bac0740a061d",
        ),
        _StemSpec(
            stem="other",
            filename="kuielab_b_other.onnx",
            n_fft=8192,
            dim_t=256,
            sha256="b0d0b63950ac332333fea2d58f68c92fd3ab0aae071398c2a8beeae1ad15b655",
        ),
        _StemSpec(
            stem="vocals",
            filename="kuielab_b_vocals.onnx",
            n_fft=6144,
            dim_t=256,
            sha256="9b7dcb9d878acb0f3e64ff3fd27750faae96577013f6d50f5996875bf4250713",
        ),
    ),
}


class MdxSeparator(BaseSeparator):
    """Separacja pretrenowanymi modelami KUIELab MDX-Net (4 stemy, 44,1 kHz, stereo)."""

    def __init__(
        self,
        model_name: str = "mdx-a",
        device: str | None = None,
        cache_dir: Path | None = None,
    ):
        if model_name not in VARIANTS:
            raise ValueError(f"Unknown MDX-Net model {model_name!r}, choose from {list(VARIANTS)}")
        self.name = model_name
        self._specs = VARIANTS[model_name]
        self.cache_dir = cache_dir if cache_dir is not None else MODEL_CACHE
        self._providers, self.device = _select_providers(device)
        # Pobieramy wszystkie 4 modele ONNX w __init__, żeby worker sygnalizował
        # etap "Loading model" podczas pierwszego pobierania wag.
        self._model_paths = {
            spec.stem: _ensure_model(spec, self.cache_dir) for spec in self._specs
        }

    @property
    def stem_names(self) -> list[str]:
        return [spec.stem for spec in self._specs]

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    def separate(
        self, input_path: Path, on_progress: ProgressCallback | None = None
    ) -> SeparationResult:
        audio = load_audio(input_path, SAMPLE_RATE, channels=2)
        return self._separate_array(audio, on_progress)

    def separate_waveform(self, audio: np.ndarray, sample_rate: int) -> SeparationResult:
        wav = torch.as_tensor(audio, dtype=torch.float32)
        if wav.dim() == 1:
            wav = wav[None]
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        elif wav.shape[0] > 2:
            wav = wav[:2]
        if sample_rate != SAMPLE_RATE and wav.shape[-1] > 0:
            wav = TAF.resample(wav, sample_rate, SAMPLE_RATE)
        return self._separate_array(wav.cpu().numpy())

    def _separate_array(
        self, audio: np.ndarray, on_progress: ProgressCallback | None = None
    ) -> SeparationResult:
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        n_samples = audio.shape[-1]
        if n_samples == 0:
            empty = {spec.stem: np.zeros((2, 0), dtype=np.float32) for spec in self._specs}
            if on_progress is not None:
                on_progress(1.0)
            return SeparationResult(stems=empty, sample_rate=SAMPLE_RATE)

        total_chunks = sum(_chunk_count(n_samples, spec) for spec in self._specs)
        done_chunks = 0

        def on_chunk() -> None:
            nonlocal done_chunks
            done_chunks += 1
            if on_progress is not None:
                on_progress(done_chunks / total_chunks)

        stems: dict[str, np.ndarray] = {}
        for spec in self._specs:
            # Ładujemy po jednej sesji ONNX naraz, żeby nie trzymać 4 modeli jednocześnie w VRAM
            session = self._open_session(self._model_paths[spec.stem])
            input_name = session.get_inputs()[0].name
            try:
                stems[spec.stem] = _separate_stem(
                    audio,
                    spec,
                    lambda x, s=session, name=input_name: s.run(None, {name: x})[0],
                    on_chunk=on_chunk,
                )
            finally:
                del session
        return SeparationResult(stems=stems, sample_rate=SAMPLE_RATE)

    def _open_session(self, model_path: Path) -> ort.InferenceSession:
        options = ort.SessionOptions()
        # Ograniczamy logi ONNX Runtime do błędów (bez szumu na stdout w CLI i workerze)
        options.log_severity_level = 3
        session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=self._providers
        )
        if self.device == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
            log.warning(
                "ONNX Runtime could not activate CUDAExecutionProvider; falling back to CPU"
            )
            self.device = "cpu"
            self._providers = ["CPUExecutionProvider"]
        return session


def _select_providers(device: str | None) -> tuple[list[str], str]:
    """Dobiera listę providerów ONNX Runtime i rzeczywistą nazwę urządzenia."""
    requested = device or default_device()
    if requested.startswith("cuda"):
        # Udostępnia biblioteki CUDA/cuDNN zainstalowane przez PyTorcha dla onnxruntime-gpu
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                log.debug("onnxruntime.preload_dlls() failed", exc_info=True)
        if "CUDAExecutionProvider" in ort.get_available_providers():
            return ["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda"
        log.warning("CUDAExecutionProvider is not available in onnxruntime; using CPU")
        return ["CPUExecutionProvider"], "cpu"
    if requested != "cpu":
        # ONNX Runtime nie ma backendu MPS; używamy CPU i raportujemy faktyczne urządzenie
        log.warning("MDX-Net ONNX backend does not support %r; using CPU", requested)
    return ["CPUExecutionProvider"], "cpu"


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(DOWNLOAD_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def _ensure_model(spec: _StemSpec, cache_dir: Path) -> Path:
    """Zwraca lokalną ścieżkę pliku .onnx, pobierając go i sprawdzając SHA-256 przy braku."""
    dst = cache_dir / spec.filename
    if dst.is_file():
        if _sha256(dst) == spec.sha256:
            return dst
        log.warning("Cached model %s failed checksum verification; re-downloading", dst)

    cache_dir.mkdir(parents=True, exist_ok=True)
    url = f"{WEIGHTS_BASE_URL}/{spec.filename}"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=cache_dir, prefix=f".{spec.filename}.", suffix=".tmp", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
            hasher = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as resp:
                while chunk := resp.read(DOWNLOAD_CHUNK_BYTES):
                    tmp.write(chunk)
                    hasher.update(chunk)
        digest = hasher.hexdigest()
        if digest != spec.sha256:
            raise MdxSeparatorError(
                f"Checksum mismatch for {spec.filename}: expected {spec.sha256}, got {digest}"
            )
        os.replace(tmp_path, dst)
        tmp_path = None
        return dst
    except MdxSeparatorError:
        raise
    except (urllib.error.URLError, OSError) as exc:
        raise MdxSeparatorError(f"Failed to download {spec.filename} from {url}: {exc}") from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _chunk_count(n_samples: int, spec: _StemSpec) -> int:
    return (n_samples + spec.gen_size - 1) // spec.gen_size


def _stft(
    waves: torch.Tensor,
    n_fft: int,
    dim_f: int,
    window: torch.Tensor,
    hop_length: int = HOP_LENGTH,
) -> torch.Tensor:
    """Liczy STFT stereo i układa kanały [L_re, L_im, R_re, R_im] obcięte do dim_f pasm."""
    batch = waves.shape[0]
    n_bins = n_fft // 2 + 1
    flat = waves.reshape(batch * 2, -1)
    spec = torch.view_as_real(
        torch.stft(
            flat,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            center=True,
            return_complex=True,
        )
    )
    # (batch * 2, n_bins, dim_t, 2) -> (batch, 4, n_bins, dim_t)
    spec = spec.permute(0, 3, 1, 2).reshape(batch, 4, n_bins, -1)
    return spec[:, :, :dim_f, :]


def _istft(
    spec: torch.Tensor,
    n_fft: int,
    chunk_size: int,
    window: torch.Tensor,
    hop_length: int = HOP_LENGTH,
) -> torch.Tensor:
    """Odtwarza falę stereo z obciętego spektrogramu (batch, 4, dim_f, dim_t)."""
    batch, _, dim_f, dim_t = spec.shape
    n_bins = n_fft // 2 + 1
    freq_pad = torch.zeros((batch, 4, n_bins - dim_f, dim_t), dtype=spec.dtype)
    full = torch.cat([spec, freq_pad], dim=2)
    complex_spec = torch.view_as_complex(
        full.reshape(batch * 2, 2, n_bins, dim_t).permute(0, 2, 3, 1).contiguous()
    )
    wave = torch.istft(
        complex_spec,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        center=True,
        length=chunk_size,
    )
    return wave.reshape(batch, 2, chunk_size)


def _separate_stem(
    audio: np.ndarray,
    spec: _StemSpec,
    run_model: Callable[[np.ndarray], np.ndarray],
    on_chunk: Callable[[], None] | None = None,
) -> np.ndarray:
    """Separuje jeden stem w kolejnych fragmentach z przycinaniem brzegów STFT."""
    n_samples = audio.shape[-1]
    n_chunks = _chunk_count(n_samples, spec)
    pad = n_chunks * spec.gen_size - n_samples
    padded = np.pad(audio, ((0, 0), (spec.trim, pad + spec.trim)), mode="constant")
    window = torch.hann_window(window_length=spec.n_fft, periodic=True)

    out = np.empty((2, n_chunks * spec.gen_size), dtype=np.float32)
    for idx in range(n_chunks):
        start = idx * spec.gen_size
        chunk = torch.from_numpy(padded[:, start : start + spec.chunk_size])[None]
        spec_in = _stft(chunk, spec.n_fft, spec.dim_f, window, spec.hop_length)
        pred = np.asarray(run_model(spec_in.numpy()), dtype=np.float32)
        wave = _istft(torch.from_numpy(pred), spec.n_fft, spec.chunk_size, window, spec.hop_length)
        out[:, start : start + spec.gen_size] = wave[0, :, spec.trim : -spec.trim].numpy()
        if on_chunk is not None:
            on_chunk()
    return out[:, :n_samples].copy()
