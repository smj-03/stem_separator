"""Dekodowanie plików audio przez ffmpeg wspólne dla backendów separacji."""

from pathlib import Path
import shutil
import subprocess

import numpy as np


def _probe_channels(path: Path) -> int:
    """Odczytuje liczbę kanałów pierwszej ścieżki audio bez dekodowania pliku."""
    if shutil.which("ffprobe") is None:
        raise RuntimeError("ffprobe is required to inspect audio files")
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=channels",
        "-of",
        "default=nw=1:nk=1",
        str(path),
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout.strip().isdigit():
        err = proc.stderr.strip() or "no audio stream found"
        raise RuntimeError(f"ffprobe failed to inspect {path.name}: {err}")
    return int(proc.stdout.strip())


def load_audio(path: Path, sample_rate: int, channels: int = 2) -> np.ndarray:
    """Dekoduje plik audio do tablicy float32 o kształcie (kanały, próbki).

    Korzysta z ffmpeg w podprocesie (bez plików tymczasowych), więc obsługuje te same
    formaty co Demucs i nie wiąże innych backendów z biblioteką demucs.
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to decode audio files")

    in_channels = _probe_channels(path)
    # ffmpeg przy `-ac 2` dla mono albo `-ac 1` dla stereo zmienia głośność o ±3 dB;
    # te przypadki konwertujemy sami (powielenie lub uśrednienie), a ffmpeg zostawiamy
    # tylko dla zgodnej liczby kanałów lub redukcji z wielokanałowego dźwięku (np. 5.1 -> stereo).
    decode_channels = in_channels if (in_channels == 1 or channels == 1) else channels

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-f",
        "f32le",
        "-ac",
        str(decode_channels),
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed to decode {path.name}: {err}")

    pcm = np.frombuffer(proc.stdout, dtype="<f4")
    # Kopia daje tablicę zapisywalną (PyTorch ostrzega przy torch.from_numpy na buforze read-only)
    wav = pcm.reshape(-1, decode_channels).T.copy()
    if decode_channels == channels:
        return wav
    if channels == 1:
        return wav.mean(axis=0, keepdims=True)
    return np.repeat(wav, channels, axis=0)
