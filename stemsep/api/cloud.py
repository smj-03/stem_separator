"""Zadania w chmurze: kolejka w SQS, stan zadań w DynamoDB, pliki w S3.

API (CloudJobManager) wysyła przesłany plik do S3, zapisuje zadanie w DynamoDB i wysyła
jego klucz do SQS. Osobny proces `stemsep worker` (Worker, na instancji EC2) odbiera
wiadomości, separuje i odsyła stemy do S3.

Tabela DynamoDB ma klucz (user_id, job_id), więc użytkownik może odczytać tylko własne
zadania: cudze zadanie wygląda tak samo jak nieistniejące. Pliki leżą w S3 pod:

    users/<user_id>/jobs/<job_id>/input.<ext>, .../stems/<stem>.wav, .../stems.zip

Bucket jest prywatny; stemy pobiera się przez podpisane (tymczasowe) adresy URL, które API
wydaje tylko właścicielowi zadania.
"""

import json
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
    JobConflict,
    JobNotFound,
    JobStatus,
    SeparatorFactory,
    UploadTooLarge,
    new_job,
    renamed_filename,
    utc_now,
    write_stems_zip,
)
from stemsep.separation import BaseSeparator

log = logging.getLogger(__name__)

PRESIGNED_URL_TTL_S = 3600
# Postęp zapisujemy w DynamoDB co kilka sekund, a nie przy każdym segmencie utworu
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


def _is_condition_failure(exc: ClientError) -> bool:
    return exc.response["Error"]["Code"] == "ConditionalCheckFailedException"


class JobStore:
    """Zadania w DynamoDB i ich pliki w S3; wspólne dla API i workera."""

    def __init__(self, table: str, bucket: str, dynamodb=None, s3=None):
        self.table = table
        self.bucket = bucket
        self.db = dynamodb or boto3.client("dynamodb")
        self.s3 = s3 or _regional_s3_client()

    # --- klucze w S3 ---

    @staticmethod
    def prefix(user_id: str, job_id: str) -> str:
        return f"users/{user_id}/jobs/{job_id}/"

    def input_key(self, job: Job) -> str:
        return self.prefix(job.user_id, job.id) + f"input{Path(job.filename).suffix.lower()}"

    def stem_key(self, job: Job, stem: str) -> str:
        return self.prefix(job.user_id, job.id) + f"stems/{stem}.wav"

    def zip_key(self, job: Job) -> str:
        return self.prefix(job.user_id, job.id) + "stems.zip"

    # --- DynamoDB ---

    def get(self, user_id: str, job_id: str) -> Job:
        if not JOB_ID_RE.fullmatch(job_id):
            raise JobNotFound(job_id)
        item = self.db.get_item(
            TableName=self.table, Key=_key(user_id, job_id), ConsistentRead=True
        ).get("Item")
        if item is None:
            raise JobNotFound(job_id)
        return Job.model_validate_json(item["data"]["S"])

    def list(self, user_id: str) -> list[Job]:
        pages = self.db.get_paginator("query").paginate(
            TableName=self.table,
            KeyConditionExpression="user_id = :u",
            ExpressionAttributeValues={":u": {"S": user_id}},
        )
        jobs = [Job.model_validate_json(item["data"]["S"]) for p in pages for item in p["Items"]]
        return sorted(jobs, key=lambda j: j.created_at, reverse=True)

    def put(
        self, job: Job, only_if_status: JobStatus | None = None, must_exist: bool = False
    ) -> None:
        """Zapisuje zadanie; warunki są sprawdzane atomowo przez DynamoDB (inaczej JobConflict)."""
        kwargs = {}
        if only_if_status is not None:
            kwargs = {
                "ConditionExpression": "#s = :expected",
                "ExpressionAttributeNames": {"#s": "status"},
                "ExpressionAttributeValues": {":expected": {"S": only_if_status.value}},
            }
        elif must_exist:
            kwargs = {"ConditionExpression": "attribute_exists(job_id)"}
        item = {
            **_key(job.user_id, job.id),
            # status i created_at osobno, żeby dało się po nich filtrować; całość w "data"
            "status": {"S": job.status.value},
            "created_at": {"S": job.created_at.isoformat()},
            "data": {"S": job.model_dump_json()},
        }
        try:
            self.db.put_item(TableName=self.table, Item=item, **kwargs)
        except ClientError as exc:
            if _is_condition_failure(exc):
                raise JobConflict(job.id) from None
            raise

    def delete(self, user_id: str, job_id: str) -> None:
        """Usuwa zadanie i jego pliki; zadania w trakcie separacji nie usuwa (JobBusy)."""
        try:
            self.db.delete_item(
                TableName=self.table,
                Key=_key(user_id, job_id),
                # Atomowo: worker nie może w tej samej chwili zacząć tego zadania
                ConditionExpression="#s <> :running",
                ExpressionAttributeNames={"#s": "status"},
                ExpressionAttributeValues={":running": {"S": JobStatus.RUNNING.value}},
            )
        except ClientError as exc:
            if _is_condition_failure(exc):
                raise JobBusy(job_id) from None
            raise
        pages = self.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self.prefix(user_id, job_id)
        )
        for page in pages:
            keys = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
            if keys:
                self.s3.delete_objects(Bucket=self.bucket, Delete={"Objects": keys})


def _key(user_id: str, job_id: str) -> dict:
    return {"user_id": {"S": user_id}, "job_id": {"S": job_id}}


class CloudJobManager:
    """Operacje API na zadaniach zalogowanego użytkownika."""

    def __init__(self, store: JobStore, queue_url: str, sqs=None):
        self.store = store
        self.queue_url = queue_url
        self.sqs = sqs or boto3.client("sqs")

    def list_jobs(self, user_id: str) -> list[Job]:
        return self.store.list(user_id)

    def get(self, user_id: str, job_id: str) -> Job:
        return self.store.get(user_id, job_id)

    def submit(
        self, user_id: str, filename: str, model: str, data: BinaryIO, max_bytes: int | None = None
    ) -> Job:
        """Wysyła plik do S3, zapisuje zadanie i dodaje je do kolejki SQS."""
        # Przesłany plik jest już w pliku tymczasowym serwera, więc rozmiar znamy od razu
        data.seek(0, os.SEEK_END)
        size = data.tell()
        data.seek(0)
        if max_bytes is not None and size > max_bytes:
            raise UploadTooLarge(f"File is larger than {max_bytes // (1024 * 1024)} MB")
        if size == 0:
            raise ValueError("Uploaded file is empty")

        job = new_job(user_id, filename, model)
        self.store.s3.upload_fileobj(data, self.store.bucket, self.store.input_key(job))
        self.store.put(job)
        body = json.dumps({"user_id": user_id, "job_id": job.id})
        self.sqs.send_message(QueueUrl=self.queue_url, MessageBody=body)
        return job

    def rename(self, user_id: str, job_id: str, name: str) -> Job:
        """Zmienia nazwę zakończonego zadania (ValueError dla niepoprawnej nazwy)."""
        job = self.store.get(user_id, job_id)
        if job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
            raise JobBusy(job_id)
        job = job.model_copy(update={"filename": renamed_filename(job.filename, name)})
        try:
            # Warunek na status: zadanie nie zostało w międzyczasie usunięte
            self.store.put(job, only_if_status=job.status)
        except JobConflict:
            raise JobNotFound(job_id) from None
        return job

    def delete(self, user_id: str, job_id: str) -> None:
        self.store.get(user_id, job_id)  # JobNotFound, także dla cudzego zadania
        # Wiadomość zadania w kolejce zostaje, ale worker go nie znajdzie i ją pominie
        self.store.delete(user_id, job_id)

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
        store: JobStore,
        queue_url: str,
        separator_factory: SeparatorFactory,
        device: str | None,
        sqs=None,
    ):
        self.store = store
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
                ref = json.loads(message["Body"])
                self.process(ref["user_id"], ref["job_id"])
            except Exception:
                log.exception("Worker error for message %s", message["Body"])
            # Usuwamy także po błędzie: zadanie ma wtedy status failed. Wiadomość wraca
            # do kolejki tylko, gdy proces padnie w trakcie (po VisibilityTimeout kolejki).
            self.sqs.delete_message(
                QueueUrl=self.queue_url, ReceiptHandle=message["ReceiptHandle"]
            )
        return bool(messages)

    def process(self, user_id: str, job_id: str) -> None:
        try:
            job = self.store.get(user_id, job_id)
        except JobNotFound:
            return  # usunięte, zanim przyszła jego kolej
        if job.status == JobStatus.RUNNING:
            # Wiadomość wróciła, bo poprzedni worker padł w trakcie. Nie ponawiamy,
            # bo przyczyną mogło być samo zadanie (np. brak pamięci).
            self._put(
                job,
                status=JobStatus.FAILED,
                stage=None,
                error="Interrupted: the worker stopped during separation.",
                finished_at=utc_now(),
            )
            return
        if job.status != JobStatus.QUEUED:
            return

        try:
            # Warunek w DynamoDB: zadanie nadal czeka (nie zostało usunięte w międzyczasie)
            job = self._put(
                job,
                only_if_status=JobStatus.QUEUED,
                status=JobStatus.RUNNING,
                stage="Loading model",
                started_at=utc_now(),
            )
        except JobConflict:
            return
        # %r: nazwa pliku pochodzi od użytkownika i może zawierać np. znaki nowej linii
        log.info("Job %s started: %r with %s", job_id, job.filename, job.model)
        try:
            with tempfile.TemporaryDirectory(prefix="stemsep-") as tmp:
                self._separate(job, Path(tmp))
        except Exception as exc:
            log.exception("Job %s failed", job_id)
            self._put(
                job,
                status=JobStatus.FAILED,
                stage=None,
                error=str(exc) or type(exc).__name__,
                finished_at=utc_now(),
            )

    def _separate(self, job: Job, tmp: Path) -> None:
        input_path = tmp / f"input{Path(job.filename).suffix.lower()}"
        self.store.s3.download_file(self.store.bucket, self.store.input_key(job), str(input_path))
        separator = self._get_separator(job.model)
        job = self._put(job, stage="Separating", device=separator.device)

        last_save = time.monotonic()

        def on_progress(progress: float) -> None:
            nonlocal job, last_save
            # Postęp tylko rośnie, nawet gdy model raportuje go nierówno
            job = job.model_copy(update={"progress": max(progress, job.progress or 0.0)})
            if time.monotonic() - last_save >= PROGRESS_SAVE_INTERVAL_S:
                last_save = time.monotonic()
                self.store.put(job, must_exist=True)

        start = time.perf_counter()
        result = separator.separate(input_path, on_progress=on_progress)
        elapsed = time.perf_counter() - start

        job = self._put(job, stage="Saving stems")
        paths = result.save(tmp / "stems")
        write_stems_zip(tmp / "stems.zip", job, paths)
        for stem, path in paths.items():
            self.store.s3.upload_file(str(path), self.store.bucket, self.store.stem_key(job, stem))
        self.store.s3.upload_file(
            str(tmp / "stems.zip"), self.store.bucket, self.store.zip_key(job)
        )

        samples = next(iter(result.stems.values())).shape[-1]
        self._put(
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
        log.info("Job %s done: separated on %s in %.1fs", job.id, separator.device, elapsed)

    def _get_separator(self, model: str) -> BaseSeparator:
        if self._separator is None or self._separator.name != model:
            # Zwalniamy poprzedni model przed załadowaniem nowego, żeby nie trzymać dwóch naraz
            self._separator = None
            self._separator = self._factory(model, self.device)
        return self._separator

    def _put(self, job: Job, only_if_status: JobStatus | None = None, **changes) -> Job:
        job = job.model_copy(update=changes)
        # Bez warunku na status zapis i tak wymaga istnienia zadania: nie wskrzeszamy usuniętych
        self.store.put(job, only_if_status=only_if_status, must_exist=only_if_status is None)
        return job
