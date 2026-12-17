"""Zadania separacji: kolejka obsługiwana przez jeden wątek roboczy i zapis stanu na dysku.

Każde zadanie ma własny katalog:

    <data_dir>/jobs/<id>/
        job.json         stan zadania (ten sam model, który zwraca API)
        input.<ext>      przesłany plik
        stems/<stem>.wav wynik separacji (32-bitowy float, jak w CLI)
        stems.zip        archiwum wszystkich stemów, tworzone przy pierwszym pobraniu

Separacja zajmuje dużo pamięci i całe CPU/GPU, dlatego zadania wykonują się po kolei,
a w pamięci trzymamy tylko ostatnio użyty model.
"""

from collections.abc import Callable
from datetime import datetime, timezone
from enum import Enum
import logging
from pathlib import Path
import queue
import shutil
import threading
import time
from typing import BinaryIO
import uuid
import zipfile

from pydantic import BaseModel

from stemsep.separation import BaseSeparator

log = logging.getLogger(__name__)

# (nazwa modelu, urządzenie) -> separator; w aplikacji to stemsep.separation.get_separator
SeparatorFactory = Callable[[str, str | None], BaseSeparator]

CHUNK_SIZE = 1024 * 1024


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class Job(BaseModel):
    """Stan zadania; ten sam obiekt jest zapisywany w job.json i zwracany przez API."""

    id: str
    filename: str
    model: str
    status: JobStatus = JobStatus.QUEUED
    stage: str | None = None  # opis bieżącego etapu dla użytkownika (po angielsku)
    progress: float | None = None  # 0-1; None, gdy model nie raportuje postępu
    error: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    device: str | None = None
    sample_rate: int | None = None
    duration_s: float | None = None  # długość utworu
    separation_s: float | None = None  # sam czas separacji, bez ładowania modelu
    stems: list[str] = []


class JobNotFound(KeyError):
    pass


class JobBusy(RuntimeError):
    """Zadania w trakcie separacji nie da się usunąć (obliczeń PyTorcha nie przerwiemy)."""


class UploadTooLarge(ValueError):
    pass


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class JobManager:
    def __init__(self, data_dir: Path, separator_factory: SeparatorFactory, device: str | None):
        self.jobs_dir = data_dir / "jobs"
        self.device = device
        self._factory = separator_factory
        self._jobs: dict[str, Job] = {}
        # Obiekty Job traktujemy jak niezmienne: każda zmiana podmienia je w słowniku pod
        # blokadą, więc wątki API zawsze widzą spójny stan.
        self._lock = threading.Lock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._separator: BaseSeparator | None = None

    # --- cykl życia ---

    def start(self) -> None:
        """Wczytuje zadania z dysku i uruchamia wątek roboczy."""
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._load()
        # Wątek-demon: zatrzymanie serwera nie czeka na koniec trwającej separacji.
        self._thread = threading.Thread(target=self._work, name="separation-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 1.0) -> None:
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout)

    def _load(self) -> None:
        jobs = []
        for path in self.jobs_dir.glob("*/job.json"):
            try:
                jobs.append(Job.model_validate_json(path.read_text()))
            except ValueError:
                log.warning("Skipping unreadable job file %s", path)

        for job in sorted(jobs, key=lambda j: j.created_at):
            if job.status == JobStatus.RUNNING:
                # Serwer zatrzymano w trakcie separacji. Nie wznawiamy jej automatycznie,
                # bo przyczyną mogło być samo zadanie (np. brak pamięci).
                job = job.model_copy(
                    update={
                        "status": JobStatus.FAILED,
                        "stage": None,
                        "error": "Interrupted: the server stopped during separation.",
                        "finished_at": utc_now(),
                    }
                )
                self._save(job)
            self._jobs[job.id] = job
            if job.status == JobStatus.QUEUED:
                self._queue.put(job.id)

    # --- operacje dla API ---

    def list_jobs(self) -> list[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        return sorted(jobs, key=lambda j: j.created_at, reverse=True)

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFound(job_id)
        return job

    def submit(
        self, filename: str, model: str, data: BinaryIO, max_bytes: int | None = None
    ) -> Job:
        """Zapisuje przesłany plik i dodaje zadanie na koniec kolejki."""
        job = new_job(filename, model)
        job_dir = self.job_dir(job.id)
        job_dir.mkdir(parents=True)
        try:
            _copy_limited(data, self.input_path(job), max_bytes)
        except BaseException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        with self._lock:
            self._jobs[job.id] = job
            self._save(job)
        self._queue.put(job.id)
        return job

    def delete(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFound(job_id)
            if job.status == JobStatus.RUNNING:
                raise JobBusy(job_id)
            # Zadanie w kolejce znika ze słownika, więc wątek roboczy je pominie
            del self._jobs[job_id]
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def input_path(self, job: Job) -> Path:
        return self.job_dir(job.id) / f"input{Path(job.filename).suffix.lower()}"

    def stem_path(self, job: Job, stem: str) -> Path:
        return self.job_dir(job.id) / "stems" / f"{stem}.wav"

    def stems_zip(self, job: Job) -> Path:
        """Zwraca archiwum ZIP ze stemami, tworząc je przy pierwszym wywołaniu."""
        path = self.job_dir(job.id) / "stems.zip"
        if not path.exists():
            # Najpierw plik tymczasowy o unikalnej nazwie: dwa równoległe żądania nie
            # nadpiszą sobie pliku, a klient nigdy nie dostanie niedokończonego archiwum.
            tmp = path.with_name(f"stems-{uuid.uuid4().hex}.tmp")
            write_stems_zip(tmp, job, {stem: self.stem_path(job, stem) for stem in job.stems})
            tmp.replace(path)
        return path

    # --- wątek roboczy ---

    def _work(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            try:
                self._run(job_id)
            except Exception:
                # Np. błąd zapisu job.json; wątek musi przeżyć, żeby obsłużyć kolejne zadania
                log.exception("Worker error for job %s", job_id)

    def _run(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != JobStatus.QUEUED:
                return  # usunięte, zanim przyszła jego kolej
            self._update(
                job_id, status=JobStatus.RUNNING, stage="Loading model", started_at=utc_now()
            )
        try:
            self._process(job_id)
        except Exception as exc:
            log.exception("Job %s failed", job_id)
            with self._lock:
                self._update(
                    job_id,
                    status=JobStatus.FAILED,
                    stage=None,
                    error=str(exc) or type(exc).__name__,
                    finished_at=utc_now(),
                )

    def _process(self, job_id: str) -> None:
        job = self.get(job_id)
        # Pierwsze użycie modelu może oznaczać pobieranie wag (setki MB), stąd osobny etap
        separator = self._get_separator(job.model)
        with self._lock:
            self._update(job_id, stage="Separating", device=separator.device)

        start = time.perf_counter()
        result = separator.separate(
            self.input_path(job), on_progress=lambda p: self._set_progress(job_id, p)
        )
        elapsed = time.perf_counter() - start

        with self._lock:
            self._update(job_id, stage="Saving stems", persist=False)
        result.save(self.job_dir(job_id) / "stems")

        samples = next(iter(result.stems.values())).shape[-1]
        with self._lock:
            self._update(
                job_id,
                status=JobStatus.DONE,
                stage=None,
                progress=1.0,
                finished_at=utc_now(),
                sample_rate=result.sample_rate,
                duration_s=samples / result.sample_rate,
                separation_s=elapsed,
                stems=list(result.stems),
            )

    def _get_separator(self, model: str) -> BaseSeparator:
        if self._separator is None or self._separator.name != model:
            # Zwalniamy poprzedni model przed załadowaniem nowego, żeby nie trzymać dwóch naraz
            self._separator = None
            self._separator = self._factory(model, self.device)
        return self._separator

    def _set_progress(self, job_id: str, progress: float) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            # Postęp tylko rośnie, nawet gdy model raportuje go nierówno
            progress = max(progress, job.progress or 0.0)
            # Postęp zmienia się często, więc zapisujemy go tylko w pamięci
            self._update(job_id, progress=progress, persist=False)

    def _update(self, job_id: str, persist: bool = True, **changes) -> None:
        """Podmienia zadanie na kopię ze zmianami; wywoływać pod blokadą."""
        job = self._jobs.get(job_id)
        if job is None:
            return
        job = job.model_copy(update=changes)
        self._jobs[job_id] = job
        if persist:
            self._save(job)

    def _save(self, job: Job) -> None:
        # Zapis przez plik tymczasowy, żeby przerwanie w połowie nie zostawiło uszkodzonego JSON-a
        path = self.job_dir(job.id) / "job.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(job.model_dump_json(indent=2))
        tmp.replace(path)


def new_job(filename: str, model: str) -> Job:
    """Tworzy zadanie w kolejce dla przesłanego pliku (wspólne dla trybu lokalnego i chmurowego)."""
    # Zostawiamy samą nazwę pliku, bez ewentualnej ścieżki od klienta; skracamy nazwę,
    # ale nie rozszerzenie, bo od niego zależy input.<ext> i dekodowanie
    name = Path(filename)
    filename = (name.stem[:200] or "audio") + name.suffix
    return Job(id=uuid.uuid4().hex, filename=filename, model=model, created_at=utc_now())


def write_stems_zip(dst: Path, job: Job, stems: dict[str, Path]) -> None:
    """Pakuje stemy do archiwum ZIP z katalogiem nazwanym jak utwór."""
    song = Path(job.filename).stem
    # ZIP_STORED: WAV-y float praktycznie się nie kompresują, a tak jest dużo szybciej
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED) as zf:
        for stem, path in stems.items():
            zf.write(path, arcname=f"{song}/{stem}.wav")


def _copy_limited(src: BinaryIO, dst: Path, max_bytes: int | None) -> None:
    """Kopiuje strumień do pliku, przerywając, gdy przekroczy max_bytes."""
    written = 0
    with dst.open("wb") as out:
        while chunk := src.read(CHUNK_SIZE):
            written += len(chunk)
            if max_bytes is not None and written > max_bytes:
                raise UploadTooLarge(f"File is larger than {max_bytes // (1024 * 1024)} MB")
            out.write(chunk)
    if written == 0:
        raise ValueError("Uploaded file is empty")
