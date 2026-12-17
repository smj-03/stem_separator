"""Testy REST API z atrapą separatora (bez prawdziwych modeli, szybkie)."""

import io
from pathlib import Path
import threading
import time
import zipfile

from fastapi.testclient import TestClient
import numpy as np
import pytest
import soundfile as sf

from stemsep.api import create_app
from stemsep.api.jobs import JobManager, JobStatus
from stemsep.separation import BaseSeparator, ProgressCallback, SeparationResult

SR = 44100
STEMS = ["drums", "bass", "other", "vocals"]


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


def wav_bytes(seconds: float = 1.0) -> bytes:
    rng = np.random.default_rng(0)
    audio = rng.uniform(-0.1, 0.1, size=(int(SR * seconds), 2)).astype("float32")
    buf = io.BytesIO()
    sf.write(buf, audio, SR, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def make_client(data_dir: Path, factory: FakeFactory | None = None, **kwargs) -> TestClient:
    app = create_app(
        data_dir=data_dir,
        device="cpu",
        separator_factory=factory or FakeFactory(),
        static_dir=None,
        **kwargs,
    )
    return TestClient(app)


def upload(client: TestClient, name: str = "My Song.wav", model: str = "htdemucs", data=None):
    files = {"file": (name, data if data is not None else wav_bytes(), "audio/wav")}
    return client.post("/api/jobs", files=files, data={"model": model})


def wait_for(client: TestClient, job_id: str, statuses=("done", "failed"), timeout=10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in statuses:
            return job
        time.sleep(0.02)
    raise TimeoutError(f"job {job_id} stuck in {job['status']}")


def test_upload_separates_and_serves_stems(tmp_path):
    with make_client(tmp_path) as client:
        res = upload(client)
        assert res.status_code == 201
        job = res.json()
        assert job["status"] == "queued"
        assert job["filename"] == "My Song.wav"

        job = wait_for(client, job["id"])
        assert job["status"] == "done", job["error"]
        assert job["stems"] == STEMS
        assert job["sample_rate"] == SR
        assert job["duration_s"] == pytest.approx(1.0)
        assert job["progress"] == 1.0
        assert job["device"] == "cpu"

        res = client.get(f"/api/jobs/{job['id']}/stems/vocals")
        assert res.status_code == 200
        assert res.headers["content-type"] == "audio/wav"
        audio, sr = sf.read(io.BytesIO(res.content))
        assert sr == SR and audio.shape == (SR, 2)

        res = client.get(f"/api/jobs/{job['id']}/stems/vocals", params={"download": True})
        assert res.headers["content-disposition"].startswith("attachment")
        assert "My%20Song%20-%20vocals.wav" in res.headers["content-disposition"]

        assert [j["id"] for j in client.get("/api/jobs").json()] == [job["id"]]


def test_zip_contains_all_stems(tmp_path):
    with make_client(tmp_path) as client:
        job = wait_for(client, upload(client).json()["id"])
        res = client.get(f"/api/jobs/{job['id']}/stems.zip")
        assert res.status_code == 200
        names = zipfile.ZipFile(io.BytesIO(res.content)).namelist()
        assert sorted(names) == sorted(f"My Song/{s}.wav" for s in STEMS)


def test_rejects_unknown_model_bad_extension_and_large_file(tmp_path):
    with make_client(tmp_path, max_upload_mb=1) as client:
        assert upload(client, model="evil/../model").status_code == 422
        assert upload(client, name="notes.txt").status_code == 400
        assert upload(client, data=b"").status_code == 400
        assert upload(client, data=wav_bytes(seconds=5)).status_code == 413
        assert client.get("/api/jobs").json() == []
        # Odrzucone przesyłki nie zostawiają katalogów na dysku
        assert list((tmp_path / "jobs").iterdir()) == []


def test_long_filename_keeps_extension(tmp_path):
    with make_client(tmp_path) as client:
        job = wait_for(client, upload(client, name="a" * 300 + ".wav").json()["id"])
        assert job["status"] == "done"
        assert job["filename"] == "a" * 200 + ".wav"


def test_failed_separation_reports_error(tmp_path):
    with make_client(tmp_path, FakeFactory(fail=True)) as client:
        job = wait_for(client, upload(client).json()["id"])
        assert job["status"] == "failed"
        assert job["error"] == "model exploded"
        assert client.get(f"/api/jobs/{job['id']}/stems/vocals").status_code == 409


def test_running_job_cannot_be_deleted_but_queued_can(tmp_path):
    gate = threading.Event()
    with make_client(tmp_path, FakeFactory(gate=gate)) as client:
        first = upload(client).json()["id"]
        second = upload(client).json()["id"]
        wait_for(client, first, statuses=("running",))

        assert client.delete(f"/api/jobs/{first}").status_code == 409
        assert client.delete(f"/api/jobs/{second}").status_code == 204
        assert not (tmp_path / "jobs" / second).exists()

        gate.set()
        assert wait_for(client, first)["status"] == "done"
        assert client.get(f"/api/jobs/{second}").status_code == 404
        assert client.delete(f"/api/jobs/{first}").status_code == 204
        assert client.get("/api/jobs").json() == []


def test_model_is_reused_between_jobs(tmp_path):
    factory = FakeFactory()
    with make_client(tmp_path, factory) as client:
        for model in ["htdemucs", "htdemucs", "umxhq"]:
            wait_for(client, upload(client, model=model).json()["id"])
    assert factory.loaded == ["htdemucs", "umxhq"]


def test_jobs_survive_restart(tmp_path):
    with make_client(tmp_path) as client:
        done = wait_for(client, upload(client).json()["id"])["id"]

    # Stan na dysku jak po zatrzymaniu serwera w trakcie separacji: jedno zadanie
    # "running" i jedno, które czekało w kolejce (wątek roboczy nie jest uruchomiony)
    manager = JobManager(tmp_path, FakeFactory(), "cpu")
    running = manager.submit("a.wav", "htdemucs", io.BytesIO(wav_bytes()))
    queued = manager.submit("b.wav", "htdemucs", io.BytesIO(wav_bytes()))
    job_json = tmp_path / "jobs" / running.id / "job.json"
    job_json.write_text(running.model_copy(update={"status": JobStatus.RUNNING}).model_dump_json())

    with make_client(tmp_path) as client:
        assert client.get(f"/api/jobs/{done}").json()["status"] == "done"
        interrupted = client.get(f"/api/jobs/{running.id}").json()
        assert interrupted["status"] == "failed"
        assert "Interrupted" in interrupted["error"]
        # Zadanie, które nie zdążyło wystartować, wraca do kolejki
        assert wait_for(client, queued.id)["status"] == "done"


def test_models_and_info(tmp_path):
    with make_client(tmp_path) as client:
        models = client.get("/api/models").json()
        assert "htdemucs" in {m["id"] for m in models}
        info = client.get("/api/info").json()
        assert info["device"] == "cpu"
        assert info["default_model"] == "htdemucs"
        assert client.get("/api/jobs/does-not-exist").status_code == 404
