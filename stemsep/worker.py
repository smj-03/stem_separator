"""Worker przetwarzający zadania separacji z kolejki SQS.

Uruchamiany osobnym procesem (`stemsep worker`, na instancji EC2 lub lokalnie w trybie dev).
Odbiera po jednej wiadomości naraz, odświeża widoczność wiadomości w trakcie długiej separacji
i zapisuje wyniki w S3 oraz DynamoDB.
"""

from collections.abc import Callable
from contextlib import contextmanager
import gc
import json
import logging
from pathlib import Path
import sys
import tempfile
import threading
import time

import boto3

from stemsep.api.cloud import JobStore
from stemsep.api.jobs import (
    Job,
    JobConflict,
    JobNotFound,
    JobStatus,
    utc_now,
    write_stems_zip,
)
from stemsep.separation import BaseSeparator

log = logging.getLogger(__name__)

# (nazwa modelu, urządzenie) -> separator; w aplikacji to stemsep.separation.get_separator
SeparatorFactory = Callable[[str, str | None], BaseSeparator]

# Postęp zapisujemy w DynamoDB co kilka sekund, a nie przy każdym segmencie utworu
PROGRESS_SAVE_INTERVAL_S = 2.0
# Przerwa po błędzie komunikacji z SQS, żeby pętla nie zasypywała logów ani systemd
POLL_ERROR_BACKOFF_S = 5.0
# Odświeżanie VisibilityTimeout w trakcie separacji: krótki limit (~10 min) pozwala szybko
# odzyskać zadanie po awarii lub `make aws_deploy`, a heartbeat podtrzymuje długie separacje.
VISIBILITY_TIMEOUT_S = 600
VISIBILITY_EXTEND_INTERVAL_S = 120.0


def _release_gpu_memory() -> None:
    """Zwalnia nieużywaną pamięć Pythona i cache CUDA po wyładowaniu poprzedniego modelu."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class Worker:
    """Pobiera zadania z SQS i wykonuje je po kolei (jedna separacja naraz na GPU)."""

    def __init__(
        self,
        store: JobStore,
        queue_url: str,
        separator_factory: SeparatorFactory,
        device: str | None,
        sqs=None,
        *,
        visibility_timeout_s: int = VISIBILITY_TIMEOUT_S,
        visibility_extend_interval_s: float = VISIBILITY_EXTEND_INTERVAL_S,
    ):
        self.store = store
        self.queue_url = queue_url
        self.sqs = sqs or boto3.client("sqs")
        self.device = device
        self.visibility_timeout_s = visibility_timeout_s
        self.visibility_extend_interval_s = visibility_extend_interval_s
        self._factory = separator_factory
        self._separator: BaseSeparator | None = None

    def run(self, backoff_s: float = POLL_ERROR_BACKOFF_S) -> None:
        while True:
            try:
                self.poll()
            except Exception:
                log.exception("Worker poll failed; retrying in %.1fs", backoff_s)
                time.sleep(backoff_s)

    def poll(self, wait_s: int = 20) -> bool:
        """Czeka na jedną wiadomość (long polling) i ją obsługuje; zwraca, czy jakaś była."""
        response = self.sqs.receive_message(
            QueueUrl=self.queue_url, MaxNumberOfMessages=1, WaitTimeSeconds=wait_s
        )
        messages = response.get("Messages", [])
        for message in messages:
            receipt = message["ReceiptHandle"]
            msg_id = message.get("MessageId")
            try:
                ref = json.loads(message["Body"])
                user_id, job_id = ref["user_id"], ref["job_id"]
            except (json.JSONDecodeError, KeyError, TypeError):
                # Uszkodzona wiadomość nigdy się nie uda, więc usuwamy ją od razu
                log.exception("Dropping malformed SQS message: %s", message["Body"])
                self._delete_message(receipt, msg_id)
                continue

            try:
                with self._visibility_heartbeat(receipt):
                    self.process(user_id, job_id)
            except Exception:
                # Błędy samej separacji process() już zapisał jako failed; wyjątek tutaj oznacza
                # np. problem z DynamoDB, więc zostawiamy wiadomość w kolejce do ponowienia.
                log.exception(
                    "Worker error for message %s; leaving in queue for retry", message["Body"]
                )
                continue
            self._delete_message(receipt, msg_id)
        return bool(messages)

    def _delete_message(self, receipt_handle: str, message_id: str | None) -> None:
        try:
            self.sqs.delete_message(QueueUrl=self.queue_url, ReceiptHandle=receipt_handle)
        except Exception:
            log.exception("Failed to delete SQS message %s", message_id)

    @contextmanager
    def _visibility_heartbeat(self, receipt_handle: str):
        """Ustawia i przedłuża VisibilityTimeout w tle, żeby długie zadania nie wracały."""
        interval = self.visibility_extend_interval_s
        if interval <= 0:
            yield
            return
        stop = threading.Event()

        def extend_once() -> None:
            try:
                self.sqs.change_message_visibility(
                    QueueUrl=self.queue_url,
                    ReceiptHandle=receipt_handle,
                    VisibilityTimeout=self.visibility_timeout_s,
                )
            except Exception:
                log.warning("Failed to extend SQS visibility timeout", exc_info=True)

        # Ustawiamy od razu przy odbiorze (skraca limit także na kolejce z dłuższym domyślnym TTL)
        extend_once()

        def loop() -> None:
            while not stop.wait(interval):
                extend_once()

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=1.0)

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
                try:
                    self.store.put(job, must_exist=True)
                except Exception:
                    # Chwilowy błąd zapisu postępu nie powinien przerywać samej separacji
                    log.warning("Failed to save progress for job %s", job.id, exc_info=True)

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
            _release_gpu_memory()
            self._separator = self._factory(model, self.device)
        return self._separator

    def _put(self, job: Job, only_if_status: JobStatus | None = None, **changes) -> Job:
        job = job.model_copy(update=changes)
        # Bez warunku na status zapis i tak wymaga istnienia zadania: nie wskrzeszamy usuniętych
        self.store.put(job, only_if_status=only_if_status, must_exist=only_if_status is None)
        return job
