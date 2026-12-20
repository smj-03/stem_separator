"""Dekodowanie plików audio przez ffmpeg wspólne dla backendów separacji."""

from pathlib import Path
import shutil
import subprocess

import numpy as np


def load_audio(path: Path, sample_rate: int, channels: int = 2) -> np.ndarray:
    """Dekoduje plik audio do tablicy float32 o kształcie (kanały, próbki).

    Korzysta z ffmpeg w podprocesie (bez plików tymczasowych), więc obsługuje te same
    formaty co Demucs i nie wiąże innych backendów z biblioteką demucs.
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to decode audio files")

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
        str(channels),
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
    return pcm.reshape(-1, channels).T.copy()
