"""Model zadania separacji i funkcje wspólne dla API i workera.

Stan zadań jest w DynamoDB, a pliki w S3 (zob. stemsep.api.cloud).
"""

from datetime import datetime, timezone
from enum import Enum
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


def write_stems_zip(dst: Path, job: Job, stems: dict[str, Path]) -> None:
    """Pakuje stemy do archiwum ZIP z katalogiem nazwanym jak utwór."""
    song = Path(job.filename).stem
    if not song.strip(".") or "/" in song or "\\" in song:
        song = "stems"
    # ZIP_STORED: WAV-y float praktycznie się nie kompresują, a tak jest dużo szybciej
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED) as zf:
        for stem, path in stems.items():
            zf.write(path, arcname=f"{song}/{stem}.wav")
