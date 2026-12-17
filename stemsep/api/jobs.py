"""Model zadania separacji i funkcje wspólne dla API i workera.

Stan zadań jest w DynamoDB, a pliki w S3 (zob. stemsep.api.cloud).
"""

from collections.abc import Callable
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
import uuid
import zipfile

from pydantic import BaseModel

from stemsep.separation import BaseSeparator

# (nazwa modelu, urządzenie) -> separator; w aplikacji to stemsep.separation.get_separator
SeparatorFactory = Callable[[str, str | None], BaseSeparator]


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class Job(BaseModel):
    """Stan zadania; ten sam obiekt jest zapisywany w DynamoDB i zwracany przez API."""

    id: str
    user_id: str  # właściciel (identyfikator "sub" z Cognito); tylko on widzi zadanie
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


class JobConflict(RuntimeError):
    """Warunkowy zapis się nie udał: zadanie usunięto lub zmieniło status w międzyczasie."""


class UploadTooLarge(ValueError):
    pass


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_job(user_id: str, filename: str, model: str) -> Job:
    """Tworzy zadanie w kolejce dla przesłanego pliku."""
    # Zostawiamy samą nazwę pliku, bez ewentualnej ścieżki od klienta; skracamy nazwę,
    # ale nie rozszerzenie, bo od niego zależy input.<ext> i dekodowanie
    name = Path(filename)
    filename = (name.stem[:200] or "audio") + name.suffix
    return Job(
        id=uuid.uuid4().hex, user_id=user_id, filename=filename, model=model, created_at=utc_now()
    )


def write_stems_zip(dst: Path, job: Job, stems: dict[str, Path]) -> None:
    """Pakuje stemy do archiwum ZIP z katalogiem nazwanym jak utwór."""
    song = Path(job.filename).stem
    # ZIP_STORED: WAV-y float praktycznie się nie kompresują, a tak jest dużo szybciej
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED) as zf:
        for stem, path in stems.items():
            zf.write(path, arcname=f"{song}/{stem}.wav")
