"""REST API aplikacji webowej (FastAPI).

Endpointy są pod /api i (poza /api/auth/*) wymagają zalogowania przez Cognito. Każdy
użytkownik widzi tylko własne zadania. Jeśli frontend jest zbudowany (frontend/dist),
serwujemy go pod /. W trybie deweloperskim frontend działa na serwerze Vite, który
przekierowuje /api tutaj.
"""

from pathlib import Path
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from stemsep.api.auth import (
    ID_COOKIE,
    REFRESH_COOKIE,
    SESSION_MAX_AGE_S,
    CognitoAuth,
    User,
    auth_router,
)
from stemsep.api.catalog import DEFAULT_MODEL, MODEL_IDS, MODELS, ModelInfo
from stemsep.api.cloud import CloudJobManager
from stemsep.api.jobs import (
    Job,
    JobBase,
    JobBusy,
    JobNotFound,
    JobStatus,
    UploadTooLarge,
    zip_filename,
)

# Katalog frontend/dist w repozytorium (pakiet jest instalowany w trybie edytowalnym)
DEFAULT_STATIC_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"
# Zapas na nagłówki formularza multipart przy wczesnym sprawdzeniu Content-Length
MULTIPART_OVERHEAD_BYTES = 64 * 1024

# Formaty dekodowane przez ffmpeg, z którego korzystają wszystkie backendy separacji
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
    max_upload_mb: int
    default_model: str
    audio_extensions: list[str]


class Me(BaseModel):
    email: str


class RenameJob(BaseModel):
    name: str


def create_app(
    jobs: CloudJobManager,
    auth: CognitoAuth,
    static_dir: Path | None = DEFAULT_STATIC_DIR,
    max_upload_mb: int = 500,
) -> FastAPI:
    """Buduje aplikację; testy podają atrapy AWS (moto) i atrapę logowania."""
    app = FastAPI(title="stemsep")
    api = APIRouter(prefix="/api")

    max_upload_bytes = max_upload_mb * 1024 * 1024

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        path = request.url.path
        if not path.startswith("/api/") or path.startswith("/api/auth/"):
            return await call_next(request)
        # Weryfikacja może pobrać klucze lub odświeżyć token przez sieć, więc poza pętlą zdarzeń
        user, new_id_token, new_refresh_token = await run_in_threadpool(
            auth.user_from_cookies, request.cookies
        )
        if user is None:
            return JSONResponse({"detail": "Not logged in"}, status_code=401)
        # Odrzucamy oczywiste przekroczenia limitu przed wczytaniem ciała do pliku tymczasowego.
        # shortcut: żądania chunked bez Content-Length sprawdza dopiero submit() po zapisie na dysk;
        # przy wystawieniu API poza localhost dodać limit w proxy lub upload prosto do S3 (presigned PUT).
        if request.method == "POST" and path == "/api/jobs":
            content_length = request.headers.get("content-length")
            if (
                content_length
                and content_length.isdigit()
                and int(content_length) > max_upload_bytes + MULTIPART_OVERHEAD_BYTES
            ):
                return JSONResponse(
                    {"detail": f"File is larger than {max_upload_mb} MB"}, status_code=413
                )
        request.state.user = user
        response = await call_next(request)
        if new_id_token:
            auth.set_cookie(response, ID_COOKIE, new_id_token, SESSION_MAX_AGE_S)
        if new_refresh_token:
            auth.set_cookie(response, REFRESH_COOKIE, new_refresh_token, SESSION_MAX_AGE_S)
        return response

    def current_user(request: Request) -> User:
        return request.state.user

    def get_job(request: Request, job_id: str) -> Job:
        try:
            return jobs.get(current_user(request).id, job_id)
        except JobNotFound:
            raise HTTPException(404, "Job not found") from None

    def get_done_job(request: Request, job_id: str) -> Job:
        job = get_job(request, job_id)
        if job.status != JobStatus.DONE:
            raise HTTPException(409, f"Job is {job.status.value}, stems are not ready")
        return job

    @api.get("/me")
    def me(request: Request) -> Me:
        return Me(email=current_user(request).email)

    @api.get("/info")
    def info() -> ServerInfo:
        return ServerInfo(
            max_upload_mb=max_upload_mb,
            default_model=DEFAULT_MODEL,
            audio_extensions=sorted(AUDIO_EXTENSIONS),
        )

    @api.get("/models")
    def list_models() -> list[ModelInfo]:
        return MODELS

    @api.get("/jobs")
    def list_jobs(request: Request) -> list[JobBase]:
        return jobs.list_jobs(current_user(request).id)

    # Endpointy synchroniczne (def): FastAPI uruchamia je w puli wątków,
    # więc wysyłanie dużych plików do S3 nie blokuje pętli zdarzeń.
    @api.post("/jobs", status_code=201)
    def create_job(
        request: Request,
        file: Annotated[UploadFile, File()],
        model: Annotated[str, Form()] = DEFAULT_MODEL,
    ) -> JobBase:
        if model not in MODEL_IDS:
            raise HTTPException(422, f"Unknown model {model!r}")
        filename = file.filename or ""
        if Path(filename).suffix.lower() not in AUDIO_EXTENSIONS:
            raise HTTPException(
                400, f"Unsupported file type. Allowed: {', '.join(sorted(AUDIO_EXTENSIONS))}"
            )
        try:
            return jobs.submit(
                current_user(request).id,
                filename,
                model,
                file.file,
                max_bytes=max_upload_bytes,
            )
        except UploadTooLarge as exc:
            raise HTTPException(413, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @api.get("/jobs/{job_id}")
    def read_job(request: Request, job_id: str) -> JobBase:
        return get_job(request, job_id)

    @api.patch("/jobs/{job_id}")
    def rename_job(request: Request, job_id: str, body: RenameJob) -> JobBase:
        try:
            return jobs.rename(current_user(request).id, job_id, body.name)
        except JobNotFound:
            raise HTTPException(404, "Job not found") from None
        except JobBusy:
            raise HTTPException(
                409, "The song can be renamed once its separation has finished"
            ) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @api.delete("/jobs/{job_id}", status_code=204)
    def delete_job(request: Request, job_id: str) -> Response:
        try:
            jobs.delete(current_user(request).id, job_id)
        except JobNotFound:
            raise HTTPException(404, "Job not found") from None
        except JobBusy:
            raise HTTPException(409, "Job is running and cannot be deleted yet") from None
        return Response(status_code=204)

    @api.get("/jobs/{job_id}/stems/{stem}")
    def download_stem(
        request: Request, job_id: str, stem: str, download: bool = False
    ) -> Response:
        job = get_done_job(request, job_id)
        # Nazwa stemu musi pochodzić z listy zadania, więc nie da się wyjść poza jego katalog
        if stem not in job.stems:
            raise HTTPException(404, "Stem not found")
        # inline: przeglądarka może odtwarzać plik; attachment: od razu go zapisuje
        return RedirectResponse(jobs.stem_download_url(job, stem, download))

    @api.get("/jobs/{job_id}/stems.zip")
    def download_zip(request: Request, job_id: str) -> Response:
        job = get_done_job(request, job_id)
        # RFC 5987: nazwy utworów często mają znaki spoza ASCII
        headers = {
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(zip_filename(job))}"
        }
        return StreamingResponse(
            jobs.iter_stems_zip(job),
            media_type="application/zip",
            headers=headers,
        )

    app.include_router(auth_router(auth))
    app.include_router(api)

    # Zbudowany frontend; montowany na końcu, żeby nie przesłaniał /api
    if static_dir is not None and static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")

    return app
