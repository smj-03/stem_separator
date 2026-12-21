"""Model zadania separacji i funkcje wspólne dla API i workera.

Stan zadań jest w DynamoDB, a pliki w S3 (zob. stemsep.api.cloud).
"""

from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from enum import Enum
import io
from pathlib import Path
import uuid
import zipfile

from pydantic import BaseModel

# Najdłuższa nazwa utworu (bez rozszerzenia), przy przesyłaniu i przy zmianie nazwy
MAX_NAME_LENGTH = 200


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class JobBase(BaseModel):
    """Publiczny stan zadania zwracany przez REST API (bez wewnętrznego user_id)."""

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


class Job(JobBase):
    """Pełny stan zadania zapisywany w DynamoDB."""

    user_id: str  # właściciel (identyfikator "sub" z Cognito); tylko on widzi zadanie


class JobNotFound(KeyError):
    pass


class JobBusy(RuntimeError):
    """Zadanie jest jeszcze przetwarzane, więc nie można go teraz zmienić.

    Usuwanie blokuje separacja w toku (obliczeń PyTorcha nie przerwiemy), a zmianę nazwy
    także kolejka, bo worker zapisuje całe zadanie i nadpisałby nową nazwę.
    """


class JobConflict(RuntimeError):
    """Warunkowy zapis się nie udał: zadanie usunięto lub zmieniło status w międzyczasie."""


class UploadTooLarge(ValueError):
    pass


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _clean_stem(stem: str) -> str:
    """Usuwa znaki sterujące i obcina nazwę; nazwy złożone z samych kropek zamienia na 'audio'."""
    cleaned = "".join(ch for ch in stem if ch.isprintable()).strip()[:MAX_NAME_LENGTH]
    # Kropki takie jak "." czy ".." tworzyłyby błędne ścieżki w archiwum ZIP (Zip Slip)
    if not cleaned.strip("."):
        return "audio"
    return cleaned


def new_job(user_id: str, filename: str, model: str) -> Job:
    """Tworzy zadanie w kolejce dla przesłanego pliku."""
    # Odcina ścieżkę zarówno w stylu POSIX, jak i Windows (np. C:\Users\...\song.wav);
    # rozszerzenia nie skracamy, bo od niego zależy input.<ext> i dekodowanie
    basename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    name = Path(basename)
    safe_name = _clean_stem(name.stem) + name.suffix
    return Job(
        id=uuid.uuid4().hex, user_id=user_id, filename=safe_name, model=model, created_at=utc_now()
    )


def renamed_filename(filename: str, name: str) -> str:
    """Nowa nazwa pliku: nazwa od użytkownika i dotychczasowe rozszerzenie.

    Rozszerzenia nie zmieniamy, bo od niego zależy klucz pliku wejściowego w S3.
    """
    name = name.strip()
    if not name:
        raise ValueError("Name can't be empty")
    if len(name) > MAX_NAME_LENGTH:
        raise ValueError(f"Name can't be longer than {MAX_NAME_LENGTH} characters")
    if "/" in name or "\\" in name or not name.isprintable():
        raise ValueError("Name can't contain slashes or control characters")
    if not name.strip("."):
        raise ValueError("Name must contain characters other than dots")
    return name + Path(filename).suffix


class _ZipStreamBuffer(io.RawIOBase):
    """Nieszukowalny bufor dla ZipFile; wymusza nagłówki strumieniowe (data descriptor)."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, b) -> int:
        self._buf.extend(b)
        return len(b)

    def drain(self) -> bytes:
        data = bytes(self._buf)
        self._buf.clear()
        return data


def zip_filename(job: Job) -> str:
    """Nazwa pobieranego archiwum ZIP ze wszystkimi stemami."""
    return f"{Path(job.filename).stem} - stems ({job.model}).zip"


def iter_stems_zip(job: Job, stems: Iterable[tuple[str, Iterable[bytes]]]) -> Iterator[bytes]:
    """Strumieniowo buduje archiwum ZIP ze stemami (bez kompresji i bez pliku tymczasowego)."""
    song = Path(job.filename).stem
    if not song.strip(".") or "/" in song or "\\" in song:
        song = "stems"
    stamp = (job.finished_at or job.created_at).timetuple()[:6]
    # Format ZIP nie obsługuje dat sprzed 1980 roku
    date_time = stamp if stamp[0] >= 1980 else (1980, 1, 1, 0, 0, 0)

    buf = _ZipStreamBuffer()
    # ZIP_STORED: WAV-y float praktycznie się nie kompresują, a tak jest dużo szybciej
    # shortcut: data descriptor bez ZIP64 zakłada pojedynczy stem < 4 GiB (~3,3 h stereo 44,1 kHz)
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for stem, chunks in stems:
            info = zipfile.ZipInfo(f"{song}/{stem}.wav", date_time=date_time)
            with zf.open(info, "w") as dst:
                for chunk in chunks:
                    dst.write(chunk)
                    if data := buf.drain():
                        yield data
            if data := buf.drain():
                yield data
    if data := buf.drain():
        yield data
