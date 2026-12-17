"""Tryb chmurowy: kolejka zadań w SQS, pliki i stan zadań w S3.

API (CloudJobManager) zapisuje przesłany plik i job.json w S3 i wysyła id zadania do SQS.
Osobny proces `stemsep worker` (Worker, na instancji EC2 z GPU) odbiera wiadomości,
separuje i odsyła stemy do S3. Klucze w S3 odpowiadają katalogom trybu lokalnego:

    jobs/<id>/job.json, jobs/<id>/input.<ext>, jobs/<id>/stems/<stem>.wav, jobs/<id>/stems.zip

Stemy pobiera się bezpośrednio z S3 przez podpisane (tymczasowe) adresy URL.
"""

import logging
import os
from pathlib import Path
import re
import tempfile
import time
from typing import BinaryIO
from urllib.parse import quote

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from stemsep.api.jobs import (
    Job,
    JobBusy,
    JobNotFound,
    JobStatus,
    SeparatorFactory,
    UploadTooLarge,
    new_job,
    utc_now,
    write_stems_zip,
)
from stemsep.separation import BaseSeparator

log = logging.getLogger(__name__)

PRESIGNED_URL_TTL_S = 3600
# Postęp zapisujemy w S3 co kilka sekund, a nie przy każdym segmencie utworu
PROGRESS_SAVE_INTERVAL_S = 2.0
# Id z adresu URL trafia do klucza S3, więc dopuszczamy tylko format z uuid4().hex
JOB_ID_RE = re.compile(r"[0-9a-f]{32}")


def _regional_s3_client():
    """Klient S3 na adresie regionalnym (bucket.s3.<region>.amazonaws.com).

    Domyślny adres globalny przez pierwsze godziny po utworzeniu bucketu odpowiada
    przekierowaniem bez nagłówków CORS, przez co mikser w przeglądarce nie pobierze stemów.
    """
    region = boto3.session.Session().region_name
    if not region:
        return boto3.client("s3")
    return boto3.client(
        "s3",
        endpoint_url=f"https://s3.{region}.amazonaws.com",
        config=Config(s3={"addressing_style": "virtual"}),
    )


class S3JobStore:
    """Odczyt i zapis zadań w S3; wspólne dla API i wątku roboczego."""

    def __init__(self, bucket: str, s3=None):
        self.bucket = bucket
        self.s3 = s3 or _regional_s3_client()

    @staticmethod
    def key(job_id: str, name: str) -> str:
        return f"jobs/{job_id}/{name}"

    def input_key(self, job: Job) -> str:
        return self.key(job.id, f"input{Path(job.filename).suffix.lower()}")

    def stem_key(self, job: Job, stem: str) -> str:
        return self.key(job.id, f"stems/{stem}.wav")

    def zip_key(self, job: Job) -> str:
        return self.key(job.id, "stems.zip")

    def load(self, job_id: str) -> Job:
        if not JOB_ID_RE.fullmatch(job_id):
            raise JobNotFound(job_id)
        try:
            obj = self.s3.get_object(Bucket=self.bucket, Key=self.key(job_id, "job.json"))
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "NoSuchKey":
                raise JobNotFound(job_id) from None
            raise
        return Job.model_validate_json(obj["Body"].read())

    def save(self, job: Job) -> None:
        self.s3.put_object(
            Bucket=self.bucket,
            Key=self.key(job.id, "job.json"),
            Body=job.model_dump_json(indent=2).encode(),
            ContentType="application/json",
        )


class CloudJobManager:
    """Odpowiednik JobManager dla API: te same operacje, ale na S3 i SQS."""

    def __init__(self, bucket: str, queue_url: str, s3=None, sqs=None):
        self.store = S3JobStore(bucket, s3)
        self.queue_url = queue_url
        self.sqs = sqs or boto3.client("sqs")

    def start(self) -> None:
        pass  # zadania przetwarza osobny proces `stemsep worker`

    def stop(self) -> None:
        pass

    def list_jobs(self) -> list[Job]:
        # shortcut: jeden GET na zadanie przy każdym odpytaniu listy; przy setkach zadań
        # przenieść stan zadań do DynamoDB
        pages = self.store.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.store.bucket, Prefix="jobs/"
        )
        jobs = []
        for page in pages:
            for obj in page.get("Contents", []):
                if obj["Key"].endswith("/job.json"):
                    try:
                        jobs.append(self.store.load(obj["Key"].split("/")[1]))
                    except JobNotFound:
                        pass  # usunięte w międzyczasie
        return sorted(jobs, key=lambda j: j.created_at, reverse=True)

    def get(self, job_id: str) -> Job:
        return self.store.load(job_id)

    def submit(
        self, filename: str, model: str, data: BinaryIO, max_bytes: int | None = None
    ) -> Job:
        """Wysyła plik do S3 i dodaje zadanie do kolejki SQS."""
        # Przesłany plik jest już w pliku tymczasowym serwera, więc rozmiar znamy od razu
        data.seek(0, os.SEEK_END)
        size = data.tell()
        data.seek(0)
        if max_bytes is not None and size > max_bytes:
            raise UploadTooLarge(f"File is larger than {max_bytes // (1024 * 1024)} MB")
        if size == 0:
            raise ValueError("Uploaded file is empty")

        job = new_job(filename, model)
        self.store.s3.upload_fileobj(data, self.store.bucket, self.store.input_key(job))
        self.store.save(job)
        self.sqs.send_message(QueueUrl=self.queue_url, MessageBody=job.id)
        return job

    def delete(self, job_id: str) -> None:
        # shortcut: odczyt statusu i usunięcie nie są atomowe; worker może zacząć zadanie
        # w tej samej chwili. Przy wielu użytkownikach: warunkowy zapis (If-Match) w S3.
        if self.get(job_id).status == JobStatus.RUNNING:
            raise JobBusy(job_id)
        # Wiadomość zadania w kolejce zostaje, ale worker nie znajdzie job.json i ją pominie
        pages = self.store.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.store.bucket, Prefix=self.store.key(job_id, "")
        )
        for page in pages:
            keys = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
            if keys:
                self.store.s3.delete_objects(Bucket=self.store.bucket, Delete={"Objects": keys})

    def download_url(self, key: str, filename: str, attachment: bool) -> str:
        """Podpisany adres URL do pliku w S3, z nazwą pliku dla przeglądarki."""
        disposition = "attachment" if attachment else "inline"
        return self.store.s3.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": self.store.bucket,
                "Key": key,
                # RFC 5987: nazwy utworów często mają znaki spoza ASCII
                "ResponseContentDisposition": f"{disposition}; filename*=UTF-8''{quote(filename)}",
            },
            ExpiresIn=PRESIGNED_URL_TTL_S,
        )


class Worker:
    """Pobiera zadania z SQS i wykonuje je po kolei (jedna separacja naraz na GPU)."""

    def __init__(
        self,
        bucket: str,
        queue_url: str,
        separator_factory: SeparatorFactory,
        device: str | None,
        s3=None,
        sqs=None,
    ):
        self.store = S3JobStore(bucket, s3)
        self.queue_url = queue_url
        self.sqs = sqs or boto3.client("sqs")
        self.device = device
        self._factory = separator_factory
        self._separator: BaseSeparator | None = None

    def run(self) -> None:
        while True:
            self.poll()

    def poll(self, wait_s: int = 20) -> bool:
        """Czeka na jedną wiadomość (long polling) i ją obsługuje; zwraca, czy jakaś była."""
        response = self.sqs.receive_message(
            QueueUrl=self.queue_url, MaxNumberOfMessages=1, WaitTimeSeconds=wait_s
        )
        messages = response.get("Messages", [])
        for message in messages:
            try:
                self.process(message["Body"])
            except Exception:
                log.exception("Worker error for job %s", message["Body"])
            # Usuwamy także po błędzie: zadanie ma wtedy status failed. Wiadomość wraca
            # do kolejki tylko, gdy proces padnie w trakcie (po VisibilityTimeout kolejki).
            self.sqs.delete_message(
                QueueUrl=self.queue_url, ReceiptHandle=message["ReceiptHandle"]
            )
        return bool(messages)

    def process(self, job_id: str) -> None:
        try:
            job = self.store.load(job_id)
        except JobNotFound:
            return  # usunięte, zanim przyszła jego kolej
        if job.status == JobStatus.RUNNING:
            # Wiadomość wróciła, bo poprzedni worker padł w trakcie. Jak w trybie lokalnym
            # nie ponawiamy, bo przyczyną mogło być samo zadanie (np. brak pamięci).
            self._save(
                job,
                status=JobStatus.FAILED,
                stage=None,
                error="Interrupted: the worker stopped during separation.",
                finished_at=utc_now(),
            )
            return
        if job.status != JobStatus.QUEUED:
            return

        job = self._save(
            job, status=JobStatus.RUNNING, stage="Loading model", started_at=utc_now()
        )
        try:
            with tempfile.TemporaryDirectory(prefix="stemsep-") as tmp:
                self._separate(job, Path(tmp))
        except Exception as exc:
            log.exception("Job %s failed", job_id)
            # Bieżący stan (np. postęp) czytamy z S3, bo _separate trzyma go lokalnie
            self._save(
                self.store.load(job_id),
                status=JobStatus.FAILED,
                stage=None,
                error=str(exc) or type(exc).__name__,
                finished_at=utc_now(),
            )

    def _separate(self, job: Job, tmp: Path) -> None:
        input_path = tmp / f"input{Path(job.filename).suffix.lower()}"
        self.store.s3.download_file(self.store.bucket, self.store.input_key(job), str(input_path))
        separator = self._get_separator(job.model)
        job = self._save(job, stage="Separating", device=separator.device)

        last_save = time.monotonic()

        def on_progress(progress: float) -> None:
            nonlocal job, last_save
            # Postęp tylko rośnie, nawet gdy model raportuje go nierówno
            job = job.model_copy(update={"progress": max(progress, job.progress or 0.0)})
            if time.monotonic() - last_save >= PROGRESS_SAVE_INTERVAL_S:
                last_save = time.monotonic()
                self.store.save(job)

        start = time.perf_counter()
        result = separator.separate(input_path, on_progress=on_progress)
        elapsed = time.perf_counter() - start

        job = self._save(job, stage="Saving stems")
        paths = result.save(tmp / "stems")
        write_stems_zip(tmp / "stems.zip", job, paths)
        for stem, path in paths.items():
            self.store.s3.upload_file(str(path), self.store.bucket, self.store.stem_key(job, stem))
        self.store.s3.upload_file(
            str(tmp / "stems.zip"), self.store.bucket, self.store.zip_key(job)
        )

        samples = next(iter(result.stems.values())).shape[-1]
        self._save(
            job,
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

    def _save(self, job: Job, **changes) -> Job:
        job = job.model_copy(update=changes)
        self.store.save(job)
        return job
