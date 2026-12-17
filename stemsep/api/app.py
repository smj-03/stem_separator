"""REST API aplikacji webowej (FastAPI).

Endpointy są pod /api; jeśli frontend jest zbudowany (frontend/dist), serwujemy go pod /.
W trybie deweloperskim frontend działa na serwerze Vite, który przekierowuje /api tutaj.
"""

import base64
from contextlib import asynccontextmanager
from pathlib import Path
import secrets
from typing import Annotated

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from stemsep.api.catalog import DEFAULT_MODEL, MODEL_IDS, MODELS, ModelInfo
from stemsep.api.jobs import (
    Job,
    JobBusy,
    JobManager,
    JobNotFound,
    JobStatus,
    SeparatorFactory,
    UploadTooLarge,
)

# Katalog frontend/dist w repozytorium (pakiet jest instalowany w trybie edytowalnym)
DEFAULT_STATIC_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"

# Formaty dekodowane przez ffmpeg, z którego korzystają oba backendy separacji
AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".oga",
    ".opus",
    ".m4a",
    ".aac",
    ".aif",
    ".aiff",
}


class ServerInfo(BaseModel):
    device: str
    max_upload_mb: int
    default_model: str
    audio_extensions: list[str]


def create_app(
    data_dir: Path = Path("data/web"),
    device: str | None = None,
    separator_factory: SeparatorFactory | None = None,
    static_dir: Path | None = DEFAULT_STATIC_DIR,
    max_upload_mb: int = 500,
    bucket: str | None = None,
    queue_url: str | None = None,
    password: str | None = None,
) -> FastAPI:
    """Buduje aplikację; separator_factory pozwala w testach podmienić prawdziwe modele.

    Z bucket i queue_url zadania trafiają do S3 i SQS, a separacje wykonuje `stemsep worker`.
    Z password każde żądanie wymaga HTTP Basic Auth (dowolny login, to hasło).
    """
    if bool(bucket) != bool(queue_url):
        raise ValueError("bucket and queue_url must be given together")
    if separator_factory is None and not bucket:
        from stemsep.separation import get_separator

        separator_factory = get_separator
    if device is None:
        # Import leniwy: ładuje PyTorcha, a testy z atrapą separatora podają device jawnie
        from stemsep.separation.device import default_device

        device = default_device()

    if bucket and queue_url:
        from stemsep.api.cloud import CloudJobManager

        jobs: JobManager | CloudJobManager = CloudJobManager(bucket, queue_url)
    else:
        jobs = JobManager(data_dir, separator_factory, device)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        jobs.start()
        yield
        jobs.stop()

    app = FastAPI(title="stemsep", lifespan=lifespan)
    app.state.jobs = jobs
    api = APIRouter(prefix="/api")

    if password:

        @app.middleware("http")
        async def basic_auth(request: Request, call_next):
            scheme, _, value = request.headers.get("authorization", "").partition(" ")
            given = ""
            if scheme.lower() == "basic":
                try:
                    given = base64.b64decode(value).decode().partition(":")[2]
                except (ValueError, UnicodeDecodeError):
                    pass
            if not secrets.compare_digest(given.encode(), password.encode()):
                # Nagłówek WWW-Authenticate sprawia, że przeglądarka sama pyta o hasło
                return Response(
                    status_code=401, headers={"WWW-Authenticate": 'Basic realm="stemsep"'}
                )
            return await call_next(request)

    def get_job(job_id: str) -> Job:
        try:
            return jobs.get(job_id)
        except JobNotFound:
            raise HTTPException(404, "Job not found") from None

    def get_done_job(job_id: str) -> Job:
        job = get_job(job_id)
        if job.status != JobStatus.DONE:
            raise HTTPException(409, f"Job is {job.status.value}, stems are not ready")
        return job

    @api.get("/info")
    def info() -> ServerInfo:
        return ServerInfo(
            device=device,
            max_upload_mb=max_upload_mb,
            default_model=DEFAULT_MODEL,
            audio_extensions=sorted(AUDIO_EXTENSIONS),
        )

    @api.get("/models")
    def list_models() -> list[ModelInfo]:
        return MODELS

    @api.get("/jobs")
    def list_jobs() -> list[Job]:
        return jobs.list_jobs()

    # Endpointy synchroniczne (def): FastAPI uruchamia je w puli wątków,
    # więc kopiowanie dużych plików nie blokuje pętli zdarzeń.
    @api.post("/jobs", status_code=201)
    def create_job(
        file: Annotated[UploadFile, File()], model: Annotated[str, Form()] = DEFAULT_MODEL
    ) -> Job:
        if model not in MODEL_IDS:
            raise HTTPException(422, f"Unknown model {model!r}")
        filename = file.filename or ""
        if Path(filename).suffix.lower() not in AUDIO_EXTENSIONS:
            raise HTTPException(
                400, f"Unsupported file type. Allowed: {', '.join(sorted(AUDIO_EXTENSIONS))}"
            )
        try:
            return jobs.submit(filename, model, file.file, max_bytes=max_upload_mb * 1024 * 1024)
        except UploadTooLarge as exc:
            raise HTTPException(413, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @api.get("/jobs/{job_id}")
    def read_job(job_id: str) -> Job:
        return get_job(job_id)

    @api.delete("/jobs/{job_id}", status_code=204)
    def delete_job(job_id: str) -> Response:
        try:
            jobs.delete(job_id)
        except JobNotFound:
            raise HTTPException(404, "Job not found") from None
        except JobBusy:
            raise HTTPException(409, "Job is running and cannot be deleted yet") from None
        return Response(status_code=204)

    @api.get("/jobs/{job_id}/stems/{stem}")
    def download_stem(job_id: str, stem: str, download: bool = False) -> Response:
        job = get_done_job(job_id)
        # Nazwa stemu musi pochodzić z listy zadania, więc nie da się wyjść poza jego katalog
        if stem not in job.stems:
            raise HTTPException(404, "Stem not found")
        filename = f"{Path(job.filename).stem} - {stem}.wav"
        if not isinstance(jobs, JobManager):
            return RedirectResponse(
                jobs.download_url(jobs.store.stem_key(job, stem), filename, download)
            )
        return FileResponse(
            jobs.stem_path(job, stem),
            media_type="audio/wav",
            filename=filename,
            # inline: przeglądarka może odtwarzać plik; attachment: od razu go zapisuje
            content_disposition_type="attachment" if download else "inline",
        )

    @api.get("/jobs/{job_id}/stems.zip")
    def download_zip(job_id: str) -> Response:
        job = get_done_job(job_id)
        filename = f"{Path(job.filename).stem} - stems ({job.model}).zip"
        if not isinstance(jobs, JobManager):
            return RedirectResponse(jobs.download_url(jobs.store.zip_key(job), filename, True))
        return FileResponse(jobs.stems_zip(job), media_type="application/zip", filename=filename)

    app.include_router(api)

    # Zbudowany frontend; montowany na końcu, żeby nie przesłaniał /api
    if static_dir is not None and static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")

    return app
