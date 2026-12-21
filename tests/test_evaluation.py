"""Testy pipeline'u ewaluacyjnego na syntetycznym MUSDB18-HQ (szybkie, bez sieci i wag)."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from stemsep.evaluation import (
    COLUMNS,
    ResourceMonitor,
    comparison_table,
    compute_si_sdr,
    evaluate,
    generate_report,
    load_tracks,
    output_csv_path,
    pending_tracks,
    prepare_estimates,
    realtime_factor,
    resolve_mode,
    summarize_model,
)
from stemsep.separation import BaseSeparator, SeparationResult

SR = 44100
STEMS = ["drums", "bass", "other", "vocals"]
TRACKS = ["Artist A - Song", "Artist B - Song"]


@pytest.fixture
def fake_musdb(tmp_path: Path) -> Path:
    """Tworzy root/test/<utwór>/{mixture,drums,bass,other,vocals}.wav jak w MUSDB18-HQ."""
    rng = np.random.default_rng(0)
    for name in TRACKS:
        track_dir = tmp_path / "test" / name
        track_dir.mkdir(parents=True)
        # Krótkie, 2-sekundowe utwory stereo przyspieszają museval (2 okna 1-sekundowe)
        stems = {s: rng.uniform(-0.1, 0.1, size=(SR * 2, 2)).astype("float32") for s in STEMS}
        for stem, audio in stems.items():
            sf.write(track_dir / f"{stem}.wav", audio, SR, subtype="FLOAT")
        sf.write(track_dir / "mixture.wav", sum(stems.values()), SR, subtype="FLOAT")
    return tmp_path


class StubSeparator(BaseSeparator):
    """Atrapa separatora zwracająca zadaną listę stemów; zlicza wywołania do testu wznawiania."""

    device = "cpu"

    def __init__(
        self,
        name: str = "stub",
        stems: list[str] | None = None,
        sample_rate: int = SR,
        scale: float = 0.25,
    ):
        self.name = name
        self._stems = stems or list(STEMS)
        self._sr = sample_rate
        self._scale = scale
        self.calls = 0

    @property
    def stem_names(self) -> list[str]:
        return list(self._stems)

    @property
    def sample_rate(self) -> int:
        return self._sr

    def separate_waveform(self, audio: np.ndarray, sample_rate: int) -> SeparationResult:
        self.calls += 1
        out = {s: (audio * self._scale).astype(np.float32) for s in self._stems}
        return SeparationResult(out, self._sr)

    def separate(self, input_path: Path, on_progress=None) -> SeparationResult:
        audio, sr = sf.read(input_path, always_2d=True, dtype="float32")
        return self.separate_waveform(audio.T, sr)


class OracleNoisySeparator(BaseSeparator):
    """Atrapa znająca referencję utworu, z kontrolowanym poziomem szumu (do rankingu modeli)."""

    device = "cpu"

    def __init__(self, name: str, root: Path, noise_std: float):
        self.name = name
        self.root = root
        self.noise_std = noise_std
        self._rng = np.random.default_rng(42)

    @property
    def stem_names(self) -> list[str]:
        return list(STEMS)

    @property
    def sample_rate(self) -> int:
        return SR

    def separate_waveform(self, audio: np.ndarray, sample_rate: int) -> SeparationResult:
        # Wyszukujemy utwór po próbce miksu, żeby dodać kontrolowany szum do prawdziwych stemów
        for track_dir in sorted((self.root / "test").iterdir()):
            mix, _ = sf.read(track_dir / "mixture.wav", always_2d=True, dtype="float32")
            # musdb/stempeg dekoduje WAV przez ffmpeg z 16-bitową kwantyzacją, stąd atol=1e-3
            if mix.shape[0] == audio.shape[1] and np.allclose(
                mix.T[:, :32], audio[:, :32], atol=1e-3
            ):
                stems = {}
                for s in STEMS:
                    ref, _ = sf.read(track_dir / f"{s}.wav", always_2d=True, dtype="float32")
                    noise = self._rng.normal(0.0, self.noise_std, size=ref.T.shape).astype(
                        np.float32
                    )
                    stems[s] = ref.T + noise
                return SeparationResult(stems, SR)
        raise AssertionError("Track not found in fake MUSDB")

    def separate(self, input_path: Path, on_progress=None) -> SeparationResult:
        raise NotImplementedError


def test_si_sdr_scale_invariance_balance_and_edge_cases():
    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 0.2, size=(2, SR * 2)).astype(np.float32)
    noise = rng.normal(0.0, 0.02, size=(2, SR * 2)).astype(np.float32)

    # Niezmienniczość względem wspólnego skalowania obu kanałów (Le Roux i in., 2019)
    base = compute_si_sdr(ref, ref + noise, SR)
    scaled = compute_si_sdr(ref, 4.5 * (ref + noise), SR)
    assert np.isfinite(base)
    assert base == pytest.approx(scaled, abs=1e-4)

    # Zniszczenie balansu L/R musi pogorszyć SI-SDR (wspólne alfa dla stereo)
    imbalanced = np.vstack([ref[0] * 3.0, ref[1] * 0.2])
    assert compute_si_sdr(ref, imbalanced, SR) < 10.0

    # Idealna estymata daje +inf; cisza daje NaN bez błędów
    assert np.isinf(compute_si_sdr(ref, ref * 2.0, SR))
    assert np.isnan(compute_si_sdr(np.zeros_like(ref), ref, SR))
    assert np.isnan(compute_si_sdr(ref, np.zeros_like(ref), SR))

    # Wyrównywanie długości (krótsza i dłuższa estymata) nie rzuca wyjątku
    short_est = (ref + noise)[:, :-100]
    long_est = np.concatenate([ref + noise, np.zeros((2, 100), dtype=np.float32)], axis=1)
    assert np.isfinite(compute_si_sdr(ref, short_est, SR))
    assert compute_si_sdr(ref, long_est, SR) == pytest.approx(base, abs=1e-4)


def test_resolve_mode_and_prepare_estimates():
    assert resolve_mode(STEMS, "auto") == "4stems"
    assert (
        resolve_mode(["drums", "bass", "other", "vocals", "guitar", "piano"], "auto") == "4stems"
    )
    assert resolve_mode(["vocals", "other"], "auto") == "2stems"
    assert resolve_mode(["vocals", "accompaniment"], "auto") == "2stems"
    assert resolve_mode(STEMS, "2stems") == "2stems"

    with pytest.raises(ValueError, match="cannot be evaluated in 4stems mode"):
        resolve_mode(["vocals", "other"], "4stems")
    with pytest.raises(ValueError, match="Unknown evaluation mode"):
        resolve_mode(STEMS, "3stems")  # type: ignore[arg-type]

    # W 4stems dodatkowe stemy (np. guitar, piano z htdemucs_6s) są sumowane do other
    ones = np.ones((2, 10), dtype=np.float32)
    six_stems = {
        "drums": ones * 1,
        "bass": ones * 2,
        "other": ones * 3,
        "vocals": ones * 4,
        "guitar": ones * 5,
        "piano": ones * 6,
    }
    est4 = prepare_estimates(six_stems, "4stems")
    assert set(est4) == set(STEMS)
    np.testing.assert_allclose(est4["other"], ones * 14)

    # W 2stems dla modelu 4-stemowego akompaniament to suma drums + bass + other
    est2_from_4 = prepare_estimates(
        {"drums": ones * 1, "bass": ones * 2, "other": ones * 3, "vocals": ones * 4},
        "2stems",
    )
    assert set(est2_from_4) == {"vocals", "accompaniment"}
    np.testing.assert_allclose(est2_from_4["accompaniment"], ones * 6)

    # W 2stems dla spleeter-2stems (vocals + other) "other" trafia do "accompaniment"
    est2_from_spleeter = prepare_estimates({"vocals": ones * 4, "other": ones * 9}, "2stems")
    np.testing.assert_allclose(est2_from_spleeter["accompaniment"], ones * 9)


def test_resource_monitor_measures_wall_time_and_ram_with_child():
    with ResourceMonitor(device="cpu", poll_interval_s=0.01) as mon:
        subprocess.run([sys.executable, "-c", "x = bytearray(2_000_000)"], check=True)
    assert mon.stats is not None
    assert mon.stats.wall_s > 0
    assert mon.stats.peak_ram_mb > 0
    assert mon.stats.peak_vram_mb is None


def test_evaluate_4stems_resumes_overwrites_and_summarizes(fake_musdb: Path, tmp_path: Path):
    tracks = load_tracks(fake_musdb, subset="test")
    assert [t.name for t in tracks] == TRACKS

    sep = StubSeparator("stub-4s")
    out_csv = output_csv_path(tmp_path, sep.name, "test", "4stems")
    progress_calls: list[tuple[int, int, str]] = []

    df1 = evaluate(
        sep,
        tracks,
        out_csv,
        on_track=lambda i, n, name, _rows: progress_calls.append((i, n, name)),
    )
    assert sep.calls == 2
    assert len(progress_calls) == 2
    assert list(df1.columns) == COLUMNS
    assert len(df1) == 8  # 2 utwory * 4 stemy
    assert (df1["mode"] == "4stems").all()
    assert (
        np.isfinite(df1[["SDR", "SIR", "SAR", "ISR", "SI_SDR", "peak_ram_mb", "rtf"]]).all().all()
    )

    # Ponowne wywołanie wznawia i pomija już policzone utwory
    assert pending_tracks(tracks, out_csv, sep.name, "4stems") == []
    assert len(pending_tracks(tracks, out_csv, sep.name, "4stems", overwrite=True)) == 2
    df2 = evaluate(sep, tracks, out_csv)
    assert sep.calls == 2
    assert len(df2) == 8

    # overwrite=True liczy wszystko od nowa
    df3 = evaluate(sep, tracks, out_csv, overwrite=True)
    assert sep.calls == 4
    assert len(df3) == 8

    summary = summarize_model(df3)
    assert list(summary.index) == ["drums", "bass", "other", "vocals", "average"]
    assert realtime_factor(df3) >= 0.0


def test_evaluate_2stems_for_two_stem_and_four_stem_models(fake_musdb: Path, tmp_path: Path):
    tracks = load_tracks(fake_musdb, subset="test", limit=1)

    # Model 2-stemowy jak spleeter-2stems (vocals + other) automatycznie przechodzi w tryb 2stems
    sep2 = StubSeparator("spleeter-2stems", stems=["vocals", "other"], scale=0.5)
    csv2 = output_csv_path(tmp_path, sep2.name, "test", "2stems")
    df2 = evaluate(sep2, tracks, csv2, mode="auto")
    assert set(df2["target"]) == {"vocals", "accompaniment"}
    assert (df2["mode"] == "2stems").all()

    # Model 4-stemowy oceniany jawnie w trybie 2stems daje te same cele (vocals, accompaniment)
    sep4 = StubSeparator("htdemucs", stems=STEMS, scale=0.25)
    csv4 = output_csv_path(tmp_path, sep4.name, "test", "2stems")
    df4 = evaluate(sep4, tracks, csv4, mode="2stems")
    assert set(df4["target"]) == {"vocals", "accompaniment"}
    assert (df4["mode"] == "2stems").all()


def test_evaluate_rejects_sample_rate_mismatch(fake_musdb: Path, tmp_path: Path):
    tracks = load_tracks(fake_musdb, subset="test", limit=1)
    bad_sep = StubSeparator("wrong-sr", sample_rate=22050)
    with pytest.raises(ValueError, match="22050 Hz"):
        evaluate(bad_sep, tracks, tmp_path / "eval_bad.csv")


def test_generate_report_ranks_models_and_writes_markdown_and_charts(
    fake_musdb: Path, tmp_path: Path
):
    tracks = load_tracks(fake_musdb, subset="test")
    report_dir = tmp_path / "reports"

    good = OracleNoisySeparator("good-model", fake_musdb, noise_std=0.002)
    weak = OracleNoisySeparator("weak-model", fake_musdb, noise_std=0.05)
    two_stem = StubSeparator("custom-2stem", stems=["vocals", "accompaniment"], scale=0.5)

    evaluate(good, tracks, output_csv_path(report_dir, good.name, "test", "4stems"))
    evaluate(weak, tracks, output_csv_path(report_dir, weak.name, "test", "4stems"))
    evaluate(two_stem, tracks, output_csv_path(report_dir, two_stem.name, "test", "2stems"))

    outputs = generate_report(report_dir, charts=True)
    assert set(outputs) == {"4stems", "2stems"}

    summary4: pd.DataFrame = outputs["4stems"]["summary"]  # type: ignore[assignment]
    assert list(summary4["model"]) == ["good-model", "weak-model"]
    assert summary4.loc[0, "mean_SDR"] > summary4.loc[1, "mean_SDR"]
    assert summary4.loc[0, "mean_SI_SDR"] > summary4.loc[1, "mean_SI_SDR"]

    md_text = outputs["4stems"]["markdown"].read_text(encoding="utf-8")  # type: ignore[union-attr]
    assert "good-model" in md_text
    assert "SI-SDR (dB)" in md_text
    assert "Szczyt RAM (MB)" in md_text

    # Sprawdzenie tabeli CSV i poprawnych nagłówków PNG dla wszystkich 3 wykresów
    reloaded = pd.read_csv(outputs["4stems"]["csv"])  # type: ignore[arg-type]
    assert list(reloaded["model"]) == ["good-model", "weak-model"]
    assert len(outputs["4stems"]["figures"]) == 3  # type: ignore[arg-type]
    for fig in outputs["4stems"]["figures"]:  # type: ignore[attr-defined]
        assert fig.is_file()
        assert fig.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Porównanie pojedynczego pliku przez comparison_table działa również bezpośrednio
    df_2s = pd.read_csv(output_csv_path(report_dir, two_stem.name, "test", "2stems"))
    tbl_2s = comparison_table(df_2s)
    assert set(tbl_2s.columns) >= {
        "model",
        "SDR_vocals",
        "SDR_accompaniment",
        "mean_SI_SDR",
        "rtf",
    }
