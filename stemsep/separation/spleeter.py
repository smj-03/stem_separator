"""Backend Spleetera uruchamiany jako podproces w osobnym środowisku.

Spleeter wymaga starego TensorFlow, który nie może współistnieć z PyTorchem w jednym
środowisku, dlatego separacja odbywa się w workers/spleeter/worker.py, a wyniki
wracają przez pliki .npy w katalogu tymczasowym.
"""

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from stemsep.separation.base import BaseSeparator, ProgressCallback, SeparationResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKER_DIR = PROJECT_ROOT / "workers" / "spleeter"
WORKER = WORKER_DIR / "worker.py"
# Wagi trzymamy w cache użytkownika, a nie w repozytorium (podobnie jak Demucs)
MODEL_CACHE = Path.home() / ".cache" / "spleeter"

STEMS = {
    "2stems": ["vocals", "other"],
    "4stems": ["vocals", "drums", "bass", "other"],
    "5stems": ["vocals", "drums", "bass", "piano", "other"],
}

# W wariancie 2stems Spleeter nazywa resztę miksu "accompaniment"; używamy nazwy "other" jak
# w innych modelach. Uwaga: to "other" zawiera też bas i perkusję, inaczej niż przy 4 stemach.
STEM_RENAMES = {"accompaniment": "other"}


# Domyślny limit czasu podprocesu Spleetera (chroni workera przed zawieszeniem TensorFlow)
DEFAULT_TIMEOUT_S = 1800.0


class SpleeterSeparatorError(RuntimeError):
    """Błąd zgłaszany, gdy podproces Spleetera zakończy się niepowodzeniem."""


class SpleeterSeparator(BaseSeparator):
    """Separacja pretrenowanym modelem Spleeter (Deezer) przez osobny proces."""

    # Spleeter działa tu zawsze na CPU w osobnym procesie
    device = "cpu"

    def __init__(self, variant: str = "4stems", timeout_s: float = DEFAULT_TIMEOUT_S):
        if variant not in STEMS:
            raise ValueError(f"Unknown Spleeter variant {variant!r}, choose from {list(STEMS)}")
        self.variant = variant
        self.name = f"spleeter-{variant}"
        self.timeout_s = timeout_s

    @property
    def stem_names(self) -> list[str]:
        return list(STEMS[self.variant])

    @property
    def sample_rate(self) -> int:
        return 44100

    def separate(
        self, input_path: Path, on_progress: ProgressCallback | None = None
    ) -> SeparationResult:
        # Podproces oddaje wynik dopiero na końcu, więc postępu nie raportujemy
        with tempfile.TemporaryDirectory(prefix="stemsep-spleeter-") as tmp:
            out_dir = Path(tmp)
            self._run_worker(Path(input_path).resolve(), out_dir)
            return self._read_output(out_dir)

    def separate_waveform(self, audio: np.ndarray, sample_rate: int) -> SeparationResult:
        # Worker przyjmuje tylko pliki, więc zapisujemy tablicę do tymczasowego WAV
        # (float, bez strat); resampling i stereo załatwia worker.
        audio = np.atleast_2d(audio)
        with tempfile.TemporaryDirectory(prefix="stemsep-spleeter-") as tmp:
            input_path = Path(tmp) / "input.wav"
            sf.write(input_path, audio.T, sample_rate, subtype="FLOAT")
            out_dir = Path(tmp) / "out"
            self._run_worker(input_path, out_dir)
            return self._read_output(out_dir)

    def _run_worker(self, input_path: Path, out_dir: Path) -> None:
        if shutil.which("uv") is None:
            raise SpleeterSeparatorError("uv is required to run the Spleeter backend")
        if not WORKER.is_file():
            raise SpleeterSeparatorError(f"Spleeter worker script not found at {WORKER}")

        env = os.environ.copy()
        # VIRTUAL_ENV głównego projektu myliłby uv przy wyborze środowiska Spleetera
        env.pop("VIRTUAL_ENV", None)
        env["MODEL_PATH"] = str(MODEL_CACHE)
        # Ukrywa GPU przed TensorFlow (np. na EC2), żeby separator.device = "cpu" było prawdą
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        # Wycisza logi TensorFlow (zostawia tylko błędy)
        env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

        cmd = [
            "uv",
            "run",
            "--frozen",
            "--project",
            str(WORKER_DIR),
            "python",
            str(WORKER),
            self.variant,
            str(input_path),
            str(out_dir),
        ]
        returncode, stderr = _run_in_process_group(cmd, env=env, timeout_s=self.timeout_s)
        if returncode != 0:
            # Ostatnie linie stderr zwykle zawierają właściwą przyczynę błędu
            tail = "\n".join(stderr.strip().splitlines()[-15:])
            raise SpleeterSeparatorError(f"Spleeter worker failed:\n{tail}")

    def _read_output(self, out_dir: Path) -> SeparationResult:
        meta = json.loads((out_dir / "meta.json").read_text())
        stems = {
            STEM_RENAMES.get(name, name): np.load(out_dir / f"{name}.npy")
            for name in meta["stems"]
        }
        return SeparationResult(stems=stems, sample_rate=meta["sample_rate"])


def _run_in_process_group(
    cmd: list[str], env: dict[str, str], timeout_s: float
) -> tuple[int, str]:
    """Uruchamia polecenie w nowej grupie procesów i czeka na wynik.

    Timeout i każde inne przerwanie (np. Ctrl+C) zabija całą grupę, czyli uv i Pythona.
    """
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        raise SpleeterSeparatorError(f"Spleeter worker timed out after {timeout_s:.0f}s") from None
    finally:
        # Ctrl+C z terminala nie dociera do nowej grupy, więc po przerwaniu zatrzymujemy ją sami
        if proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
    return proc.returncode, stderr
