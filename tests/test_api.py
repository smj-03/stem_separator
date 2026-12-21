"""Testy REST API, workera i logowania na atrapie AWS (moto), bez prawdziwych modeli.

Tokeny Cognito podpisujemy własnym kluczem RSA, więc weryfikacja tokenów jest prawdziwa.
"""

import io
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
import zipfile

import boto3
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
import jwt
from moto import mock_aws
import numpy as np
import pytest
import soundfile as sf

from stemsep.api import create_app
from stemsep.api.auth import ID_COOKIE, REFRESH_COOKIE, STATE_COOKIE, CognitoAuth
from stemsep.api.cloud import CloudJobManager, JobStore
from stemsep.api.jobs import JobNotFound, JobStatus
from stemsep.separation import MDX_MODELS, BaseSeparator, ProgressCallback, SeparationResult
from stemsep.separation.spleeter import STEMS as SPLEETER_STEMS
from stemsep.worker import Worker

SR = 44100
STEMS = ["drums", "bass", "other", "vocals"]
BUCKET = "stemsep-test"
TABLE = "stemsep-test-jobs"
REGION = "eu-central-1"
POOL_ID = f"{REGION}_test"
ISSUER = f"https://cognito-idp.{REGION}.amazonaws.com/{POOL_ID}"
CLIENT_ID = "test-client"
SIGNING_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class FakeSeparator(BaseSeparator):
    """Każdy stem to 1/4 miksu. Może czekać na zdarzenie, żeby zatrzymać zadanie w trakcie."""

    device = "cpu"

    def __init__(self, name: str, gate: threading.Event | None = None, fail: bool = False):
        self.name = name
        self.gate = gate
        self.fail = fail

    @property
    def stem_names(self) -> list[str]:
        return STEMS

    @property
    def sample_rate(self) -> int:
        return SR

    def separate_waveform(self, audio: np.ndarray, sample_rate: int) -> SeparationResult:
        return SeparationResult({s: audio / 4 for s in STEMS}, sample_rate)

    def separate(
        self, input_path: Path, on_progress: ProgressCallback | None = None
    ) -> SeparationResult:
        if self.gate is not None:
            assert self.gate.wait(5)
        if self.fail:
            raise RuntimeError("model exploded")
        audio, sr = sf.read(input_path, always_2d=True, dtype="float32")
        if on_progress is not None:
            on_progress(0.5)
        return self.separate_waveform(audio.T, sr)


class FakeFactory:
    """Zastępuje get_separator; zapamiętuje, które modele były ładowane."""

    def __init__(self, gate: threading.Event | None = None, fail: bool = False):
        self.gate = gate
        self.fail = fail
        self.loaded: list[str] = []

    def __call__(self, model: str, device: str | None = None) -> BaseSeparator:
        self.loaded.append(model)
        return FakeSeparator(model, gate=self.gate, fail=self.fail)


class StaticJwks:
    """Zamiast pobierać klucze puli Cognito z internetu zwraca klucz testowy."""

    def get_signing_key_from_jwt(self, token: str):
        return SimpleNamespace(key=SIGNING_KEY.public_key())


def id_token(user: str, expires_in: int = 3600, **claims) -> str:
    payload = {
        "sub": user,
        "email": f"{user}@example.com",
        "aud": CLIENT_ID,
        "iss": ISSUER,
        "token_use": "id",
        "exp": int(time.time()) + expires_in,
        **claims,
    }
    return jwt.encode(payload, SIGNING_KEY, algorithm="RS256")


def wav_bytes(seconds: float = 1.0) -> bytes:
    rng = np.random.default_rng(0)
    audio = rng.uniform(-0.1, 0.1, size=(int(SR * seconds), 2)).astype("float32")
    buf = io.BytesIO()
    sf.write(buf, audio, SR, format="WAV", subtype="FLOAT")
    return buf.getvalue()


@pytest.fixture
def queue_url(monkeypatch):
    for name, value in {
        "AWS_DEFAULT_REGION": REGION,
        "AWS_ACCESS_KEY_ID": "test",
        "AWS_SECRET_ACCESS_KEY": "test",
    }.items():
        monkeypatch.setenv(name, value)
    with mock_aws():
        boto3.client("s3").create_bucket(
            Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION}
        )
        boto3.client("dynamodb").create_table(
            TableName=TABLE,
            AttributeDefinitions=[
                {"AttributeName": "user_id", "AttributeType": "S"},
                {"AttributeName": "job_id", "AttributeType": "S"},
            ],
            KeySchema=[
                {"AttributeName": "user_id", "KeyType": "HASH"},
                {"AttributeName": "job_id", "KeyType": "RANGE"},
            ],
            BillingMode="PAY_PER_REQUEST",
        )
        yield boto3.client("sqs").create_queue(QueueName="jobs")["QueueUrl"]


def make_auth() -> CognitoAuth:
    return CognitoAuth(
        domain="https://auth.example.com",
        region=REGION,
        user_pool_id=POOL_ID,
        client_id=CLIENT_ID,
        client_secret="secret",
        public_url="http://localhost:8000",
        jwks_client=StaticJwks(),
    )


def make_client(queue_url: str, user: str | None = "alice", **kwargs) -> TestClient:
    jobs = CloudJobManager(JobStore(TABLE, BUCKET), queue_url)
    client = TestClient(create_app(jobs, make_auth(), static_dir=None, **kwargs))
    if user:
        client.cookies.set(ID_COOKIE, id_token(user))
    return client


def make_worker(queue_url: str, factory: FakeFactory | None = None) -> Worker:
    return Worker(JobStore(TABLE, BUCKET), queue_url, factory or FakeFactory(), "cpu")


def upload(client: TestClient, name: str = "My Song.wav", model: str = "htdemucs", data=None):
    files = {"file": (name, data if data is not None else wav_bytes(), "audio/wav")}
    return client.post("/api/jobs", files=files, data={"model": model})


def s3_keys() -> list[str]:
    return [
        o["Key"] for o in boto3.client("s3").list_objects_v2(Bucket=BUCKET).get("Contents", [])
    ]


def test_job_goes_through_queue_dynamodb_and_s3(queue_url, caplog):
    caplog.set_level("INFO", logger="stemsep")
    worker = make_worker(queue_url)
    client = make_client(queue_url)

    job = upload(client).json()
    assert job["status"] == "queued"
    assert "user_id" not in job
    assert worker.poll(wait_s=0)
    done = client.get(f"/api/jobs/{job['id']}").json()
    assert done["status"] == "done"
    assert "user_id" not in done
    assert done["stems"] == STEMS
    assert done["progress"] == 1.0
    assert [j["id"] for j in client.get("/api/jobs").json()] == [job["id"]]
    started, finished = caplog.messages
    assert started == f"Job {job['id']} started: 'My Song.wav' with htdemucs"
    assert finished.startswith(f"Job {job['id']} done: separated on cpu in ")

    # Pliki leżą w katalogu właściciela, a worker nie wysyła już osobnego stems.zip
    prefix = f"users/alice/jobs/{job['id']}/"
    assert sorted(s3_keys()) == sorted(
        [prefix + "input.wav", *(f"{prefix}stems/{s}.wav" for s in STEMS)]
    )
    stem = client.get(f"/api/jobs/{job['id']}/stems/vocals", follow_redirects=False)
    assert stem.status_code == 307
    assert "X-Amz-Signature" in stem.headers["location"]
    archive = client.get(f"/api/jobs/{job['id']}/stems.zip")
    assert archive.status_code == 200
    assert archive.headers["content-type"] == "application/zip"
    assert (
        archive.headers["content-disposition"]
        == "attachment; filename*=UTF-8''My%20Song%20-%20stems%20%28htdemucs%29.zip"
    )
    vocals_bytes = (
        boto3.client("s3")
        .get_object(Bucket=BUCKET, Key=f"{prefix}stems/vocals.wav")["Body"]
        .read()
    )
    with zipfile.ZipFile(io.BytesIO(archive.content)) as zf:
        assert zf.testzip() is None
        assert sorted(zf.namelist()) == sorted(f"My Song/{s}.wav" for s in STEMS)
        assert zf.read("My Song/vocals.wav") == vocals_bytes
    assert not any(key.endswith("/stems.zip") for key in s3_keys())

    assert client.delete(f"/api/jobs/{job['id']}").status_code == 204
    assert client.get("/api/jobs").json() == []
    assert s3_keys() == []
    assert client.get("/api/jobs/..%2F..%2Fsecret").status_code == 404


def test_users_only_see_their_own_jobs(queue_url):
    alice = make_client(queue_url, user="alice")
    bob = make_client(queue_url, user="bob")
    job_id = upload(alice).json()["id"]
    make_worker(queue_url).poll(wait_s=0)

    assert bob.get("/api/jobs").json() == []
    # Cudze zadanie wygląda dokładnie jak nieistniejące
    assert bob.get(f"/api/jobs/{job_id}").status_code == 404
    assert bob.get(f"/api/jobs/{job_id}/stems/vocals").status_code == 404
    assert bob.get(f"/api/jobs/{job_id}/stems.zip").status_code == 404
    assert bob.delete(f"/api/jobs/{job_id}").status_code == 404
    assert alice.get(f"/api/jobs/{job_id}").json()["status"] == "done"


def test_requires_login(queue_url):
    client = make_client(queue_url, user=None)
    for path in ["/api/jobs", "/api/info", "/api/me", "/api/models"]:
        assert client.get(path).status_code == 401
    assert upload(client).status_code == 401

    for token in [
        "not-a-jwt",
        id_token("eve", aud="other-client"),
        id_token("eve", iss="https://evil.example.com"),
        id_token("eve", token_use="access"),
        jwt.encode({"sub": "eve"}, "a-32-byte-hmac-secret-for-hs256!", algorithm="HS256"),
    ]:
        client.cookies.set(ID_COOKIE, token)
        assert client.get("/api/jobs").status_code == 401


def test_login_flow_sets_session_cookies(queue_url, monkeypatch):
    client = make_client(queue_url, user=None)
    login = client.get("/api/auth/login", follow_redirects=False)
    assert login.headers["location"].startswith("https://auth.example.com/oauth2/authorize?")
    state = login.cookies[STATE_COOKIE]

    tokens = {"id_token": id_token("alice"), "refresh_token": "refresh"}
    monkeypatch.setattr(CognitoAuth, "_token", lambda self, params: tokens)
    bad_callback = client.get("/api/auth/callback?code=c&state=wrong")
    assert bad_callback.status_code == 400
    assert "text/html" in bad_callback.headers["content-type"]
    # Zły callback usuwa ciasteczko state, więc zaczynamy nowy przepływ logowania
    login = client.get("/api/auth/login", follow_redirects=False)
    state = login.cookies[STATE_COOKIE]
    callback = client.get(f"/api/auth/callback?code=c&state={state}", follow_redirects=False)
    assert callback.status_code == 303
    assert callback.cookies[REFRESH_COOKIE] == "refresh"
    assert client.get("/api/me").json() == {"email": "alice@example.com"}

    logout = client.get("/api/auth/logout", follow_redirects=False)
    assert logout.headers["location"].startswith("https://auth.example.com/logout?")
    assert client.get("/api/me").status_code == 401


def test_expired_id_token_is_refreshed(queue_url, monkeypatch):
    client = make_client(queue_url, user=None)
    client.cookies.set(ID_COOKIE, id_token("alice", expires_in=-60))
    assert client.get("/api/jobs").status_code == 401

    fresh = id_token("alice")
    monkeypatch.setattr(
        CognitoAuth, "_token", lambda self, params: {"id_token": fresh, "refresh_token": "r2"}
    )
    client.cookies.set(REFRESH_COOKIE, "refresh")
    response = client.get("/api/jobs")
    assert response.status_code == 200
    assert response.cookies[ID_COOKIE] == fresh
    assert response.cookies[REFRESH_COOKIE] == "r2"


def test_rejects_unknown_model_bad_extension_and_large_file(queue_url):
    client = make_client(queue_url, max_upload_mb=1)
    assert upload(client, model="evil/../model").status_code == 422
    assert upload(client, name="notes.txt").status_code == 400
    assert upload(client, data=b"").status_code == 400
    assert upload(client, data=wav_bytes(seconds=5)).status_code == 413
    assert client.get("/api/jobs").json() == []
    assert s3_keys() == []


def test_long_filename_keeps_extension(queue_url):
    client = make_client(queue_url)
    job = upload(client, name="a" * 300 + ".wav").json()
    make_worker(queue_url).poll(wait_s=0)
    job = client.get(f"/api/jobs/{job['id']}").json()
    assert job["status"] == "done"
    assert job["filename"] == "a" * 200 + ".wav"


def test_finished_job_can_be_renamed(queue_url):
    client = make_client(queue_url)
    job_id = upload(client, name="My Song.wav").json()["id"]
    make_worker(queue_url).poll(wait_s=0)
    queued_id = upload(client).json()["id"]

    response = client.patch(f"/api/jobs/{job_id}", json={"name": "  Better Name  "})
    assert response.status_code == 200
    # Rozszerzenie zostaje, więc plik wejściowy w S3 dalej się zgadza
    assert response.json()["filename"] == "Better Name.wav"
    assert client.get(f"/api/jobs/{job_id}").json()["filename"] == "Better Name.wav"
    stem = client.get(f"/api/jobs/{job_id}/stems/vocals?download=true", follow_redirects=False)
    query = parse_qs(urlsplit(stem.headers["location"]).query)
    assert query["response-content-disposition"] == [
        "attachment; filename*=UTF-8''Better%20Name%20-%20vocals.wav"
    ]
    archive = client.get(f"/api/jobs/{job_id}/stems.zip")
    assert (
        archive.headers["content-disposition"]
        == "attachment; filename*=UTF-8''Better%20Name%20-%20stems%20%28htdemucs%29.zip"
    )
    with zipfile.ZipFile(io.BytesIO(archive.content)) as zf:
        assert sorted(zf.namelist()) == sorted(f"Better Name/{s}.wav" for s in STEMS)

    for bad in ["", "   ", ".", "..", "...", "a/b", "a\\b", "tab\there", "x" * 201]:
        assert client.patch(f"/api/jobs/{job_id}", json={"name": bad}).status_code == 422
    # Worker zapisuje całe zadanie, więc nazwę w kolejce nadpisałby; zmiana dopiero po separacji
    assert client.patch(f"/api/jobs/{queued_id}", json={"name": "Later"}).status_code == 409
    bob = make_client(queue_url, user="bob")
    assert bob.patch(f"/api/jobs/{job_id}", json={"name": "Mine"}).status_code == 404
    assert client.patch(f"/api/jobs/{'0' * 32}", json={"name": "Ghost"}).status_code == 404
    assert client.get(f"/api/jobs/{job_id}").json()["filename"] == "Better Name.wav"


def test_failed_separation_reports_error(queue_url):
    client = make_client(queue_url)
    job_id = upload(client).json()["id"]
    make_worker(queue_url, FakeFactory(fail=True)).poll(wait_s=0)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "failed"
    assert job["error"] == "model exploded"
    assert client.get(f"/api/jobs/{job_id}/stems/vocals").status_code == 409
    assert client.get(f"/api/jobs/{job_id}/stems.zip").status_code == 409


def test_running_job_cannot_be_deleted_but_queued_can(queue_url):
    gate = threading.Event()
    worker = make_worker(queue_url, FakeFactory(gate=gate))
    client = make_client(queue_url)
    first = upload(client).json()["id"]
    second = upload(client).json()["id"]

    thread = threading.Thread(target=worker.poll, kwargs={"wait_s": 0})
    thread.start()
    deadline = time.monotonic() + 5
    while client.get(f"/api/jobs/{first}").json()["status"] != "running":
        assert time.monotonic() < deadline
        time.sleep(0.01)

    assert client.delete(f"/api/jobs/{first}").status_code == 409
    assert client.delete(f"/api/jobs/{second}").status_code == 204
    gate.set()
    thread.join(5)
    assert client.get(f"/api/jobs/{first}").json()["status"] == "done"
    # Wiadomość usuniętego zadania worker pomija
    assert worker.poll(wait_s=0)
    assert client.get(f"/api/jobs/{second}").status_code == 404


def test_model_is_reused_between_jobs(queue_url):
    factory = FakeFactory()
    worker = make_worker(queue_url, factory)
    client = make_client(queue_url)
    for model in ["htdemucs", "htdemucs", "umxhq"]:
        upload(client, model=model)
        worker.poll(wait_s=0)
    assert factory.loaded == ["htdemucs", "umxhq"]


def test_interrupted_job_is_marked_failed(queue_url):
    worker = make_worker(queue_url)
    client = make_client(queue_url)
    job_id = upload(client).json()["id"]
    # Stan jak po awarii workera w trakcie: zadanie running, a wiadomość wróciła do kolejki
    job = worker.store.get("alice", job_id)
    worker.store.put(job.model_copy(update={"status": JobStatus.RUNNING}))
    worker.poll(wait_s=0)
    result = client.get(f"/api/jobs/{job_id}").json()
    assert result["status"] == "failed"
    assert "Interrupted" in result["error"]
    assert not worker.poll(wait_s=0)


def test_me_models_and_info(queue_url):
    client = make_client(queue_url)
    assert client.get("/api/me").json() == {"email": "alice@example.com"}
    models = {m["id"]: m for m in client.get("/api/models").json()}
    assert "htdemucs" in models
    # Frontend pokazuje stemy z katalogu jeszcze przed separacją, więc muszą zgadzać się z modelem
    for variant, stems in SPLEETER_STEMS.items():
        assert set(models[f"spleeter-{variant}"]["stems"]) == set(stems)
    for mdx_model in MDX_MODELS:
        assert set(models[mdx_model]["stems"]) == set(STEMS)
    info = client.get("/api/info").json()
    assert info["default_model"] == "htdemucs"
    assert client.get("/api/jobs/does-not-exist").status_code == 404


def test_worker_keeps_message_on_db_error_and_recovers(queue_url, monkeypatch):
    # VisibilityTimeout=0 sprawia, że nieusunięta wiadomość wraca od razu przy kolejnym poll()
    client = make_client(queue_url)
    worker = Worker(
        JobStore(TABLE, BUCKET),
        queue_url,
        FakeFactory(),
        "cpu",
        visibility_timeout_s=0,
        visibility_extend_interval_s=0.0,
    )
    sqs = boto3.client("sqs")
    sqs.set_queue_attributes(QueueUrl=queue_url, Attributes={"VisibilityTimeout": "0"})

    # 1) Błąd DynamoDB przy odczycie: zadanie zostaje queued, wiadomość nie znika, druga próba kończy się done
    job_id = upload(client).json()["id"]
    real_get = worker.store.get
    fail_get = True

    def flaky_get(user_id, jid):
        nonlocal fail_get
        if fail_get:
            fail_get = False
            raise RuntimeError("dynamodb outage")
        return real_get(user_id, jid)

    monkeypatch.setattr(worker.store, "get", flaky_get)
    assert worker.poll(wait_s=0)
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "queued"
    assert worker.poll(wait_s=0)
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "done"

    # 2) Błąd zapisu statusu failed po awarii separacji: zadanie wraca jako running -> Interrupted i daje się usunąć
    failing_worker = Worker(
        JobStore(TABLE, BUCKET),
        queue_url,
        FakeFactory(fail=True),
        "cpu",
        visibility_timeout_s=0,
        visibility_extend_interval_s=0.0,
    )
    job2 = upload(client).json()["id"]
    real_put = failing_worker.store.put
    fail_failed_put = True

    def flaky_failed_put(job, *args, **kwargs):
        nonlocal fail_failed_put
        if job.status == JobStatus.FAILED and fail_failed_put:
            fail_failed_put = False
            raise RuntimeError("dynamodb outage on fail")
        return real_put(job, *args, **kwargs)

    monkeypatch.setattr(failing_worker.store, "put", flaky_failed_put)
    assert failing_worker.poll(wait_s=0)
    assert client.get(f"/api/jobs/{job2}").json()["status"] == "running"
    # Kolejny poll widzi running i oznacza jako Interrupted
    assert failing_worker.poll(wait_s=0)
    result = client.get(f"/api/jobs/{job2}").json()
    assert result["status"] == "failed"
    assert "Interrupted" in result["error"]
    assert client.delete(f"/api/jobs/{job2}").status_code == 204

    # 3) Uszkodzony JSON w SQS jest od razu usuwany (nie blokuje kolejki)
    sqs.send_message(QueueUrl=queue_url, MessageBody="not-json")
    assert worker.poll(wait_s=0)
    assert not worker.poll(wait_s=0)


def test_submit_cleans_up_on_dynamodb_or_sqs_failure(queue_url, monkeypatch):
    store = JobStore(TABLE, BUCKET)
    manager = CloudJobManager(store, queue_url)

    # Błąd DynamoDB sprząta wrzucony plik z S3
    monkeypatch.setattr(
        store, "put", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("db down"))
    )
    with pytest.raises(RuntimeError, match="db down"):
        manager.submit("alice", "song.wav", "htdemucs", io.BytesIO(wav_bytes()))
    assert s3_keys() == []

    # Błąd SQS sprząta zarówno wpis w DynamoDB, jak i plik z S3
    store = JobStore(TABLE, BUCKET)
    manager = CloudJobManager(store, queue_url)
    monkeypatch.setattr(
        manager.sqs, "send_message", lambda **kw: (_ for _ in ()).throw(RuntimeError("sqs down"))
    )
    with pytest.raises(RuntimeError, match="sqs down"):
        manager.submit("alice", "song.wav", "htdemucs", io.BytesIO(wav_bytes()))
    assert store.list("alice") == []
    assert s3_keys() == []


def test_store_delete_missing_or_invalid_id_raises_not_found(queue_url):
    store = JobStore(TABLE, BUCKET)
    with pytest.raises(JobNotFound):
        store.delete("alice", "0" * 32)
    with pytest.raises(JobNotFound):
        store.delete("alice", "../evil")


def test_sanitizes_tricky_filenames_and_prevents_zip_slip(queue_url):
    from stemsep.api.jobs import new_job

    assert new_job("alice", "bad\n\tname.wav", "htdemucs").filename == "badname.wav"

    client = make_client(queue_url)
    worker = make_worker(queue_url)

    cases = [
        ("...wav", "audio.wav", "audio"),
        ("..wav", "audio.wav", "audio"),
        (r"C:\Users\alice\Track.wav", "Track.wav", "Track"),
    ]
    for raw_name, expected_filename, expected_dir in cases:
        job = upload(client, name=raw_name).json()
        assert job["filename"] == expected_filename
        assert worker.poll(wait_s=0)
        archive = client.get(f"/api/jobs/{job['id']}/stems.zip")
        assert archive.status_code == 200
        with zipfile.ZipFile(io.BytesIO(archive.content)) as zf:
            names = zf.namelist()
            assert all(not n.startswith(("..", "/", "\\")) for n in names)
            assert sorted(names) == sorted(f"{expected_dir}/{s}.wav" for s in STEMS)


def test_rejects_oversized_content_length_before_reading(queue_url):
    client = make_client(queue_url, max_upload_mb=1)
    response = client.post(
        "/api/jobs",
        content=b"",
        headers={"Content-Length": str(5 * 1024 * 1024), "Content-Type": "multipart/form-data"},
    )
    assert response.status_code == 413


def test_worker_survives_progress_save_error(queue_url, monkeypatch):
    import stemsep.worker as worker_mod

    monkeypatch.setattr(worker_mod, "PROGRESS_SAVE_INTERVAL_S", 0.0)
    worker = make_worker(queue_url)
    client = make_client(queue_url)
    job_id = upload(client).json()["id"]

    real_put = worker.store.put
    failed_once = False

    def flaky_put(job, *args, **kwargs):
        nonlocal failed_once
        if job.status == JobStatus.RUNNING and job.progress and not failed_once:
            failed_once = True
            raise RuntimeError("transient dynamodb error")
        return real_put(job, *args, **kwargs)

    monkeypatch.setattr(worker.store, "put", flaky_put)
    assert worker.poll(wait_s=0)
    assert failed_once
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "done"


def test_worker_extends_visibility_during_long_job(queue_url, monkeypatch):
    gate = threading.Event()
    worker = Worker(
        JobStore(TABLE, BUCKET),
        queue_url,
        FakeFactory(gate=gate),
        "cpu",
        visibility_timeout_s=120,
        visibility_extend_interval_s=0.05,
    )
    extended: list[int] = []
    real_change = worker.sqs.change_message_visibility

    def spy_change(**kwargs):
        extended.append(kwargs["VisibilityTimeout"])
        return real_change(**kwargs)

    monkeypatch.setattr(worker.sqs, "change_message_visibility", spy_change)
    client = make_client(queue_url)
    upload(client)

    thread = threading.Thread(target=worker.poll, kwargs={"wait_s": 0})
    thread.start()
    deadline = time.monotonic() + 5
    # Natychmiastowe ustawienie przy odbiorze + co najmniej jedno odnowienie w tle
    while len(extended) < 2:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    gate.set()
    thread.join(5)
    assert extended[0] == 120
    assert len(extended) >= 2


def test_worker_run_retries_after_poll_error(queue_url, monkeypatch):
    worker = make_worker(queue_url)
    attempts = 0

    def flaky_poll():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("sqs unreachable")
        raise KeyboardInterrupt

    monkeypatch.setattr(worker, "poll", flaky_poll)
    with pytest.raises(KeyboardInterrupt):
        worker.run(backoff_s=0.0)
    assert attempts == 2


def test_iter_stems_zip_closes_s3_body_on_early_abort(queue_url, monkeypatch):
    client = make_client(queue_url)
    job_id = upload(client).json()["id"]
    make_worker(queue_url).poll(wait_s=0)

    store = JobStore(TABLE, BUCKET)
    manager = CloudJobManager(store, queue_url)
    job = store.get("alice", job_id)

    closed: list[bool] = []
    real_get = store.s3.get_object

    def tracked_get(**kwargs):
        resp = real_get(**kwargs)
        body = resp["Body"]
        orig_close = body.close

        def close():
            closed.append(True)
            return orig_close()

        body.close = close
        return resp

    monkeypatch.setattr(store.s3, "get_object", tracked_get)
    stream = manager.iter_stems_zip(job)
    assert next(stream)
    stream.close()
    assert closed == [True]
