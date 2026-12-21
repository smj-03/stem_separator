"""Stan zadań w DynamoDB, pliki w S3 i kolejkowanie w SQS dla API.

API (CloudJobManager) wysyła przesłany plik do S3, zapisuje zadanie w DynamoDB i wysyła
jego klucz do SQS. Osobny proces `stemsep worker` (zob. stemsep.worker) odbiera
wiadomości, separuje i odsyła stemy do S3.

Tabela DynamoDB ma klucz (user_id, job_id), więc użytkownik może odczytać tylko własne
zadania: cudze zadanie wygląda tak samo jak nieistniejące. Pliki leżą w S3 pod:

    users/<user_id>/jobs/<job_id>/input.<ext>, .../stems/<stem>.wav

Bucket jest prywatny; stemy pobiera się przez podpisane (tymczasowe) adresy URL, które API
wydaje tylko właścicielowi zadania, a archiwum ZIP jest składane strumieniowo z tych plików.
"""

from collections.abc import Iterator
from contextlib import closing
import json
import logging
import os
from pathlib import Path
import re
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
    UploadTooLarge,
    iter_stems_zip,
    new_job,
    renamed_filename,
)

log = logging.getLogger(__name__)

PRESIGNED_URL_TTL_S = 3600
# Domyślne 1 KiB w botocore StreamingBody.iter_chunks generuje setki tysięcy małych iteracji
ZIP_STREAM_CHUNK_BYTES = 256 * 1024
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
            # Spójny odczyt: odświeżenie zaraz po dodaniu/usunięciu/zmianie nazwy widzi nowy stan
            ConsistentRead=True,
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
        """Usuwa zadanie i jego pliki; brak zadania daje JobNotFound, a w trakcie - JobBusy."""
        if not JOB_ID_RE.fullmatch(job_id):
            raise JobNotFound(job_id)
        try:
            self.db.delete_item(
                TableName=self.table,
                Key=_key(user_id, job_id),
                # Atomowo: wpis musi istnieć, a worker nie może w tej chwili zacząć separacji
                ConditionExpression="attribute_exists(job_id) AND #s <> :running",
                ExpressionAttributeNames={"#s": "status"},
                ExpressionAttributeValues={":running": {"S": JobStatus.RUNNING.value}},
            )
        except ClientError as exc:
            if _is_condition_failure(exc):
                # Warunek nie przechodzi także dla nieistniejącego wpisu (np. równoległe usunięcie)
                self.get(user_id, job_id)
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
        input_key = self.store.input_key(job)
        self.store.s3.upload_fileobj(data, self.store.bucket, input_key)
        try:
            self.store.put(job)
        except Exception:
            self._delete_s3_object_quietly(input_key)
            raise
        try:
            body = json.dumps({"user_id": user_id, "job_id": job.id})
            self.sqs.send_message(QueueUrl=self.queue_url, MessageBody=body)
        except Exception:
            # Sprzątamy wpis i plik, żeby zadanie nie utknęło na zawsze w stanie queued
            try:
                self.store.delete(user_id, job.id)
            except Exception:
                log.exception("Failed to clean up job %s after SQS error", job.id)
            raise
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
        # Wiadomość zadania w kolejce zostaje, ale worker go nie znajdzie i ją pominie
        self.store.delete(user_id, job_id)

    def stem_download_url(self, job: Job, stem: str, attachment: bool = False) -> str:
        """Podpisany adres URL do pojedynczego stemu w S3."""
        filename = f"{Path(job.filename).stem} - {stem}.wav"
        disposition = "attachment" if attachment else "inline"
        return self.store.s3.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": self.store.bucket,
                "Key": self.store.stem_key(job, stem),
                # RFC 5987: nazwy utworów często mają znaki spoza ASCII
                "ResponseContentDisposition": f"{disposition}; filename*=UTF-8''{quote(filename)}",
            },
            ExpiresIn=PRESIGNED_URL_TTL_S,
        )

    def iter_stems_zip(self, job: Job) -> Iterator[bytes]:
        """Strumieniuje archiwum ZIP ze stemami pobieranymi na bieżąco z S3."""

        def stem_streams() -> Iterator[tuple[str, Iterator[bytes]]]:
            for stem in job.stems:
                body = self.store.s3.get_object(
                    Bucket=self.store.bucket, Key=self.store.stem_key(job, stem)
                )["Body"]
                with closing(body):
                    yield stem, body.iter_chunks(chunk_size=ZIP_STREAM_CHUNK_BYTES)

        with closing(stem_streams()) as streams:
            yield from iter_stems_zip(job, streams)

    def _delete_s3_object_quietly(self, key: str) -> None:
        try:
            self.store.s3.delete_object(Bucket=self.store.bucket, Key=key)
        except Exception:
            log.exception("Failed to remove orphan S3 object %s", key)
