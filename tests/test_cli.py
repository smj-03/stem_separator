"""Testy interfejsu wiersza poleceń (stemsep.cli) bez uruchamiania prawdziwych modeli."""

import numpy as np
import soundfile as sf
from typer.testing import CliRunner

from stemsep import cli
from stemsep.separation import SeparationResult

runner = CliRunner()


def test_separate_runs_separator_with_progress_and_saves_wavs(tmp_path, monkeypatch):
    audio_path = tmp_path / "song.wav"
    sf.write(audio_path, np.zeros((4410, 2), dtype="float32"), 44100)
    captured: dict = {}

    class StubSeparator:
        name = "htdemucs"
        device = "cpu"

        def separate(self, path):
            captured["path"] = path
            return SeparationResult({"vocals": np.zeros((2, 100), dtype="float32")}, 44100)

    def fake_get_separator(model, device=None, *, progress=False):
        captured.update(model=model, device=device, progress=progress)
        return StubSeparator()

    monkeypatch.setattr(cli, "get_separator", fake_get_separator)
    out_dir = tmp_path / "out"
    result = runner.invoke(
        cli.app, ["separate", str(audio_path), "--model", "htdemucs", "--out", str(out_dir)]
    )

    assert result.exit_code == 0, result.output
    assert captured == {"model": "htdemucs", "device": None, "progress": True, "path": audio_path}
    assert (out_dir / "htdemucs" / "song" / "vocals.wav").is_file()
    assert "Separated with htdemucs on cpu" in result.output


def test_serve_and_worker_report_missing_required_options(monkeypatch):
    for var in (
        "STEMSEP_BUCKET",
        "STEMSEP_QUEUE_URL",
        "STEMSEP_TABLE",
        "STEMSEP_COGNITO_DOMAIN",
        "STEMSEP_COGNITO_POOL_ID",
        "STEMSEP_COGNITO_CLIENT_ID",
        "STEMSEP_COGNITO_CLIENT_SECRET",
    ):
        monkeypatch.delenv(var, raising=False)

    serve_res = runner.invoke(cli.app, ["serve"])
    assert serve_res.exit_code == 2
    assert "--bucket" in serve_res.output

    worker_res = runner.invoke(cli.app, ["worker"])
    assert worker_res.exit_code == 2
    assert "--queue-url" in worker_res.output
