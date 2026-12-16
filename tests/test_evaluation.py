"""Testy ewaluacji na sztucznym, kilkusekundowym MUSDB i separatorze bez sieci (szybkie)."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stemsep import evaluation
from stemsep.separation import BaseSeparator, SeparationResult

SR = 44100
STEMS = ["drums", "bass", "other", "vocals"]
TRACKS = ["Artist A - Song", "Artist B - Song"]


@pytest.fixture
def fake_musdb(tmp_path):
    """Tworzy root/test/<utwór>/{mixture,drums,bass,other,vocals}.wav jak w MUSDB18-HQ."""
    rng = np.random.default_rng(0)
    for name in TRACKS:
        track_dir = tmp_path / "test" / name
        track_dir.mkdir(parents=True)
        stems = {s: rng.uniform(-0.1, 0.1, size=(SR * 3, 2)).astype("float32") for s in STEMS}
        for stem, audio in stems.items():
            sf.write(track_dir / f"{stem}.wav", audio, SR, subtype="FLOAT")
        sf.write(track_dir / "mixture.wav", sum(stems.values()), SR, subtype="FLOAT")
    return tmp_path


class QuarterSeparator(BaseSeparator):
    """Separator-atrapa: każdy stem to 1/4 miksu. Liczy wywołania, żeby sprawdzić wznawianie."""

    name = "quarter"
    device = "cpu"

    def __init__(self):
        self.calls = 0

    @property
    def stem_names(self) -> list[str]:
        return STEMS

    @property
    def sample_rate(self) -> int:
        return SR

    def separate_waveform(self, audio: np.ndarray, sample_rate: int) -> SeparationResult:
        self.calls += 1
        return SeparationResult({s: audio / 4 for s in STEMS}, sample_rate)

    def separate(self, input_path: Path) -> SeparationResult:
        raise NotImplementedError


def test_evaluate_writes_scores_for_every_track_and_stem(fake_musdb, tmp_path):
    tracks = evaluation.load_tracks(fake_musdb)
    out_csv = tmp_path / "reports" / "eval.csv"

    df = evaluation.evaluate(QuarterSeparator(), tracks, out_csv)

    assert out_csv.exists()
    assert list(df.columns) == evaluation.COLUMNS
    assert set(df["track"]) == set(TRACKS)
    assert len(df) == len(TRACKS) * len(STEMS)
    assert df[evaluation.METRICS].notna().all().all()

    summary = evaluation.summarize(df)
    assert set(summary.index) == set(STEMS)
    assert evaluation.realtime_factor(df) > 0


def test_evaluate_resumes_without_repeating_tracks(fake_musdb, tmp_path):
    out_csv = tmp_path / "eval.csv"
    separator = QuarterSeparator()

    evaluation.evaluate(separator, evaluation.load_tracks(fake_musdb, limit=1), out_csv)
    df = evaluation.evaluate(separator, evaluation.load_tracks(fake_musdb), out_csv)

    assert separator.calls == len(TRACKS)  # pierwszy utwór nie był separowany drugi raz
    assert len(df) == len(TRACKS) * len(STEMS)


def test_load_tracks_fails_on_empty_dataset(tmp_path):
    (tmp_path / "test").mkdir()
    with pytest.raises(FileNotFoundError):
        evaluation.load_tracks(tmp_path)
