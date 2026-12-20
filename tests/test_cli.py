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


def test_evaluate_and_report_cli_commands(tmp_path, monkeypatch):
    # Minimalny katalog MUSDB18-HQ z 1 utworem 2-sekundowym
    rng = np.random.default_rng(1)
    sr = 44100
    track_dir = tmp_path / "musdb" / "test" / "Artist - Track"
    track_dir.mkdir(parents=True)
    stems = {
        s: rng.uniform(-0.1, 0.1, size=(sr * 2, 2)).astype("float32")
        for s in ("drums", "bass", "other", "vocals")
    }
    for s, audio in stems.items():
        sf.write(track_dir / f"{s}.wav", audio, sr, subtype="FLOAT")
    sf.write(track_dir / "mixture.wav", sum(stems.values()), sr, subtype="FLOAT")

    class StubSep:
        device = "cpu"
        sample_rate = sr

        def __init__(self, name: str):
            self.name = name

        @property
        def stem_names(self) -> list[str]:
            return ["drums", "bass", "other", "vocals"]

        def separate_waveform(self, audio: np.ndarray, sample_rate: int) -> SeparationResult:
            return SeparationResult({s: audio * 0.25 for s in self.stem_names}, sample_rate)

    monkeypatch.setattr(cli, "get_separator", lambda model, device=None: StubSep(model))

    reports_dir = tmp_path / "reports"
    eval_res = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--model",
            "stub-a",
            "--model",
            "stub-b",
            "--root",
            str(tmp_path / "musdb"),
            "--out",
            str(reports_dir),
            "--report",
        ],
    )
    assert eval_res.exit_code == 0, eval_res.output
    assert (reports_dir / "eval_stub-a_test.csv").is_file()
    assert (reports_dir / "eval_stub-b_test.csv").is_file()
    assert (reports_dir / "summary_4stems.csv").is_file()
    assert (reports_dir / "summary_4stems.md").is_file()
    assert (reports_dir / "figures" / "sdr_by_stem_4stems.png").is_file()

    rep_res = runner.invoke(cli.app, ["report", "--dir", str(reports_dir), "--no-charts"])
    assert rep_res.exit_code == 0, rep_res.output
    assert "stub-a" in rep_res.output
    assert "stub-b" in rep_res.output

    # --all-4stems wybiera wszystkie modele 4-stemowe z katalogu i wyklucza się z --model
    conflict = runner.invoke(
        cli.app,
        ["evaluate", "--all-4stems", "--model", "htdemucs", "--root", str(tmp_path / "musdb")],
    )
    assert conflict.exit_code == 2

    loaded: list[str] = []

    def tracking_factory(model: str, device=None):
        loaded.append(model)
        return StubSep(model)

    monkeypatch.setattr(cli, "get_separator", tracking_factory)
    all_res = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--all-4stems",
            "--root",
            str(tmp_path / "musdb"),
            "--out",
            str(tmp_path / "all"),
        ],
    )
    assert all_res.exit_code == 0, all_res.output
    assert loaded == [
        "htdemucs",
        "htdemucs_ft",
        "mdx_extra",
        "mdx-a",
        "mdx-b",
        "umxhq",
        "umxl",
        "spleeter-4stems",
    ]
