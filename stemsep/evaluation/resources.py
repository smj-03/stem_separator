"""Pomiar czasu wykonania i zużycia pamięci (RAM oraz VRAM) podczas separacji.

Monitor RAM sumuje pamięć RSS bieżącego procesu i wszystkich procesów potomnych
(próbkowaną co 50 ms), dzięki czemu uchwyci również podproces TensorFlow Spleetera.
Na CUDA mierzy szczytowy VRAM zarówno z alokatora PyTorcha, jak i z CUDA mem_get_info
(co obejmuje także sesje ONNX Runtime GPU w MDX-Net).
"""

from dataclasses import dataclass
import logging
import sys
import threading
import time

import psutil

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResourceStats:
    """Wynik pomiaru zasobów pojedynczej separacji."""

    wall_s: float
    peak_ram_mb: float
    peak_vram_mb: float | None


def _rss_tree_bytes(proc: psutil.Process) -> int:
    """Bieżące zużycie RSS procesu i jego aktywnych procesów potomnych (w bajtach)."""
    total = 0
    try:
        total += proc.memory_info().rss
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return 0
    try:
        children = proc.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return total
    for child in children:
        try:
            total += child.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return total


def _cuda_module():
    """Zwraca torch.cuda, jeśli torch jest załadowany i CUDA jest dostępna."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        return torch.cuda
    return None


def _cuda_used_bytes(cuda) -> int:
    free, total = cuda.mem_get_info()
    return int(total - free)


class ResourceMonitor:
    """Kontekst mierzący czas ścienny, szczytowy RAM (z podprocesami) i opcjonalnie VRAM."""

    def __init__(self, device: str = "cpu", poll_interval_s: float = 0.05):
        self.device = device
        self.poll_interval_s = poll_interval_s
        self.stats: ResourceStats | None = None

        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start = 0.0
        self._peak_ram_bytes = 0
        self._cuda = None
        self._cuda_baseline_bytes = 0
        self._peak_cuda_delta_bytes = 0

    def _sample(self) -> None:
        rss = _rss_tree_bytes(self._proc)
        self._peak_ram_bytes = max(self._peak_ram_bytes, rss)
        if self._cuda is not None:
            try:
                delta = max(0, _cuda_used_bytes(self._cuda) - self._cuda_baseline_bytes)
                self._peak_cuda_delta_bytes = max(self._peak_cuda_delta_bytes, delta)
            except RuntimeError:
                log.debug("Failed to sample CUDA memory", exc_info=True)

    def _poll_loop(self) -> None:
        while not self._stop.wait(self.poll_interval_s):
            self._sample()

    def __enter__(self):
        if self.device.startswith("cuda"):
            self._cuda = _cuda_module()
        if self._cuda is not None:
            self._cuda.synchronize()
            self._cuda.reset_peak_memory_stats()
            self._cuda_baseline_bytes = _cuda_used_bytes(self._cuda)
            self._peak_cuda_delta_bytes = 0

        self._peak_ram_bytes = _rss_tree_bytes(self._proc)
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._cuda is not None:
            self._cuda.synchronize()
        wall_s = time.perf_counter() - self._start

        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._sample()

        peak_vram_mb: float | None = None
        if self._cuda is not None:
            torch_peak = int(self._cuda.max_memory_allocated())
            peak_vram_bytes = max(torch_peak, self._peak_cuda_delta_bytes)
            peak_vram_mb = peak_vram_bytes / (1024 * 1024)

        self.stats = ResourceStats(
            wall_s=wall_s,
            peak_ram_mb=self._peak_ram_bytes / (1024 * 1024),
            peak_vram_mb=peak_vram_mb,
        )
