"""Testy trybu chmurowego (S3 + SQS) na atrapie AWS z biblioteki moto."""

import boto3
from fastapi.testclient import TestClient
from moto import mock_aws
import pytest
from test_api import STEMS, FakeFactory, upload

from stemsep.api import create_app
from stemsep.api.cloud import Worker
from stemsep.api.jobs import JobStatus

BUCKET = "stemsep-test"


@pytest.fixture
def queue_url(monkeypatch):
    for name, value in {
        "AWS_DEFAULT_REGION": "eu-central-1",
        "AWS_ACCESS_KEY_ID": "test",
        "AWS_SECRET_ACCESS_KEY": "test",
    }.items():
        monkeypatch.setenv(name, value)
    with mock_aws():
        boto3.client("s3").create_bucket(
            Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": "eu-central-1"}
        )
        yield boto3.client("sqs").create_queue(QueueName="jobs")["QueueUrl"]


def make_client(queue_url: str) -> TestClient:
    app = create_app(
        device="cpu", static_dir=None, bucket=BUCKET, queue_url=queue_url, password="secret"
    )
    return TestClient(app)


def test_job_goes_through_queue_and_s3(queue_url):
    worker = Worker(BUCKET, queue_url, FakeFactory(), "cpu")
    with make_client(queue_url) as client:
        assert client.get("/api/jobs").status_code == 401
        client.auth = ("any", "secret")

        job = upload(client).json()
        assert job["status"] == "queued"
        assert worker.poll(wait_s=0)
        done = client.get(f"/api/jobs/{job['id']}").json()
        assert done["status"] == "done"
        assert done["stems"] == STEMS
        assert done["progress"] == 1.0

        stem = client.get(f"/api/jobs/{job['id']}/stems/vocals", follow_redirects=False)
        assert stem.status_code == 307
        assert "X-Amz-Signature" in stem.headers["location"]
        archive = client.get(f"/api/jobs/{job['id']}/stems.zip", follow_redirects=False)
        assert "stems.zip" in archive.headers["location"]

        assert client.delete(f"/api/jobs/{job['id']}").status_code == 204
        assert client.get("/api/jobs").json() == []
        assert boto3.client("s3").list_objects_v2(Bucket=BUCKET)["KeyCount"] == 0
        assert client.get("/api/jobs/..%2F..%2Fsecret").status_code == 404


def test_failed_interrupted_and_deleted_jobs(queue_url):
    worker = Worker(BUCKET, queue_url, FakeFactory(fail=True), "cpu")
    with make_client(queue_url) as client:
        client.auth = ("any", "secret")
        failed = upload(client).json()["id"]
        worker.poll(wait_s=0)
        assert client.get(f"/api/jobs/{failed}").json()["error"] == "model exploded"

        # Zadanie usunięte z kolejki przed startem: worker pomija wiadomość
        deleted = upload(client).json()["id"]
        assert client.delete(f"/api/jobs/{deleted}").status_code == 204
        assert worker.poll(wait_s=0)

        # Wiadomość wróciła po awarii workera: zadanie ma już status running
        interrupted = upload(client).json()["id"]
        job = worker.store.load(interrupted)
        worker.store.save(job.model_copy(update={"status": JobStatus.RUNNING}))
        worker.poll(wait_s=0)
        result = client.get(f"/api/jobs/{interrupted}").json()
        assert result["status"] == "failed"
        assert "Interrupted" in result["error"]
        assert not worker.poll(wait_s=0)
