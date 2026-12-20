import json
import subprocess

import numpy as np
import pytest
import soundfile as sf

from stemsep.separation import SeparationResult
from stemsep.separation.audio import load_audio

SR = 44100


@pytest.fixture
def short_wav(tmp_path):
    path = tmp_path / "noise.wav"
    rng = np.random.default_rng(0)
    audio = rng.uniform(-0.1, 0.1, size=(SR * 3, 2)).astype("float32")
    sf.write(path, audio, SR)
    return path


def test_result_save_roundtrips_float_audio(tmp_path):
    stem = np.full((2, SR), 1.5, dtype="float32")  # > 1.0 zostałoby obcięte w 16-bitowym PCM
    paths = SeparationResult({"vocals": stem}, SR).save(tmp_path / "out")
    data, sr = sf.read(paths["vocals"], always_2d=True)
    assert sr == SR
    np.testing.assert_allclose(data.T, stem)


def test_load_audio_decodes_stereo_mono_and_resamples(tmp_path, short_wav):
    stereo = load_audio(short_wav, SR, channels=2)
    assert stereo.shape == (2, SR * 3)
    assert stereo.dtype == np.float32
    assert stereo.flags.writeable

    mono_path = tmp_path / "mono_22k.wav"
    sf.write(mono_path, np.full((22050, 1), 0.25, dtype="float32"), 22050)
    decoded = load_audio(mono_path, SR, channels=2)
    assert decoded.shape[0] == 2
    assert abs(decoded.shape[1] - SR) <= 16
    np.testing.assert_allclose(decoded[0], decoded[1], atol=1e-5)

    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        load_audio(tmp_path / "missing.wav", SR)


def test_demucs_progress_callback_tracks_bag_shifts_and_empty_length():
    from stemsep.separation.demucs import _progress_callback

    assert _progress_callback(None, 1000, 1) is None

    seen: list[float] = []
    cb = _progress_callback(seen.append, length=1000, shifts=2)
    # Zdarzenia start są ignorowane
    cb(
        {
            "state": "start",
            "model_idx_in_bag": 0,
            "shift_idx": 0,
            "segment_offset": 500,
            "models": 2,
        }
    )
    assert seen == []

    cb({"state": "end", "model_idx_in_bag": 0, "shift_idx": 0, "segment_offset": 500, "models": 2})
    cb(
        {
            "state": "end",
            "model_idx_in_bag": 1,
            "shift_idx": 1,
            "segment_offset": 1000,
            "models": 2,
        }
    )
    assert seen == pytest.approx([0.125, 1.0])

    # Pusta długość nie może dzielić przez zero
    zero_seen: list[float] = []
    zero_cb = _progress_callback(zero_seen.append, length=0, shifts=0)
    zero_cb(
        {"state": "end", "model_idx_in_bag": 0, "shift_idx": 0, "segment_offset": 0, "models": 1}
    )
    assert zero_seen == [0.0]


def test_openunmix_chunked_reconstructs_seamlessly_and_reports_progress():
    import torch

    from stemsep.separation.openunmix import _separate_chunked

    # Sztuczny model: 2 stemy = 0.25x i 0.75x wejścia, pozwala sprawdzić składanie zakładek
    def fake_model(chunk: torch.Tensor) -> torch.Tensor:
        return torch.stack([chunk * 0.25, chunk * 0.75], dim=1)

    audio = torch.linspace(-0.5, 0.5, 250).repeat(1, 2, 1)
    progress: list[float] = []
    out = _separate_chunked(
        fake_model, audio, "cpu", segment=100, overlap=20, on_progress=progress.append
    )
    assert out.shape == (1, 2, 2, 250)
    torch.testing.assert_close(out[:, 0], audio * 0.25, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out[:, 1], audio * 0.75, atol=1e-5, rtol=1e-5)
    assert progress == sorted(progress)
    assert progress[-1] == 1.0


def test_get_separator_defaults_demucs_progress_false(monkeypatch):
    from stemsep.separation import get_separator
    import stemsep.separation.demucs as demucs_mod

    captured: dict = {}

    class StubDemucs:
        def __init__(self, model, device=None, progress=False):
            captured.update(model=model, device=device, progress=progress)

    monkeypatch.setattr(demucs_mod, "DemucsSeparator", StubDemucs)
    get_separator("htdemucs", device="cpu")
    assert captured == {"model": "htdemucs", "device": "cpu", "progress": False}

    get_separator("htdemucs", device="cpu", progress=True)
    assert captured["progress"] is True


def test_spleeter_error_paths_and_output_renaming(tmp_path, monkeypatch):
    from stemsep.separation.spleeter import SpleeterSeparator, SpleeterSeparatorError

    sep = SpleeterSeparator("2stems", timeout_s=1.0)
    # _read_output zamienia accompaniment -> other
    np.save(tmp_path / "vocals.npy", np.ones((2, 10), dtype=np.float32))
    np.save(tmp_path / "accompaniment.npy", np.zeros((2, 10), dtype=np.float32))
    (tmp_path / "meta.json").write_text(
        json.dumps({"sample_rate": 44100, "stems": ["vocals", "accompaniment"]})
    )
    res = sep._read_output(tmp_path)
    assert set(res.stems) == {"vocals", "other"}

    # Timeout podprocesu daje SpleeterSeparatorError
    def raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=1.0)

    monkeypatch.setattr(subprocess, "run", raise_timeout)
    with pytest.raises(SpleeterSeparatorError, match="timed out"):
        sep._run_worker(tmp_path / "in.wav", tmp_path)

    # Niezerowy kod wyjścia dołącza końcówkę stderr
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, "", "line1\nboom"),
    )
    with pytest.raises(SpleeterSeparatorError, match="boom"):
        sep._run_worker(tmp_path / "in.wav", tmp_path)


# --- Poniższe testy ładują prawdziwe wagi Demucsa (pobierane raz, ~80 MB) ---


@pytest.fixture(scope="session")
def separator():
    from stemsep.separation.demucs import DemucsSeparator

    return DemucsSeparator("htdemucs", device="cpu")


@pytest.mark.slow
def test_demucs_returns_four_stereo_stems(separator, short_wav):
    result = separator.separate(short_wav)
    assert set(result.stems) == {"drums", "bass", "other", "vocals"}
    for audio in result.stems.values():
        assert audio.shape == (2, SR * 3)
        assert np.isfinite(audio).all()


@pytest.mark.slow
def test_demucs_handles_mono_array_and_resampling(separator):
    mono_22k = np.zeros(22050 * 2, dtype="float32")  # cisza, mono, inne próbkowanie
    result = separator.separate_waveform(mono_22k, 22050)
    assert result.sample_rate == separator.sample_rate
    for audio in result.stems.values():
        assert audio.shape[0] == 2
        assert np.isfinite(audio).all()  # cisza nie może dać NaN


# --- Spleeter: wybór modelu (szybkie, bez uruchamiania TensorFlow) ---


def test_get_separator_picks_spleeter_by_name():
    from stemsep.separation import get_separator
    from stemsep.separation.spleeter import SpleeterSeparator

    separator = get_separator("spleeter-2stems")
    assert isinstance(separator, SpleeterSeparator)
    assert separator.name == "spleeter-2stems"
    assert separator.device == "cpu"
    assert separator.stem_names == ["vocals", "other"]


def test_spleeter_rejects_unknown_variant():
    from stemsep.separation.spleeter import SpleeterSeparator

    with pytest.raises(ValueError):
        SpleeterSeparator("3stems")


# --- Spleeter: prawdziwa separacja w osobnym środowisku (TensorFlow, wagi ~150 MB) ---


@pytest.mark.slow
def test_spleeter_returns_four_stereo_stems(short_wav):
    from stemsep.separation.spleeter import SpleeterSeparator

    # on_progress przekazuje worker aplikacji webowej; Spleeter je przyjmuje, ale nie wywołuje
    result = SpleeterSeparator("4stems").separate(short_wav, on_progress=lambda p: None)
    assert set(result.stems) == {"drums", "bass", "other", "vocals"}
    for audio in result.stems.values():
        assert audio.shape == (2, SR * 3)
        assert np.isfinite(audio).all()


@pytest.mark.slow
def test_spleeter_handles_mono_array_and_resampling():
    from stemsep.separation.spleeter import SpleeterSeparator

    mono_22k = np.zeros(22050 * 2, dtype="float32")  # cisza, mono, inne próbkowanie
    result = SpleeterSeparator("2stems").separate_waveform(mono_22k, 22050)
    assert set(result.stems) == {"vocals", "other"}  # Spleeter zwraca "accompaniment"
    assert result.sample_rate == 44100
    for audio in result.stems.values():
        assert audio.shape[0] == 2
        assert np.isfinite(audio).all()


# --- Open-Unmix ---


def test_openunmix_rejects_unknown_model():
    from stemsep.separation.openunmix import OpenUnmixSeparator

    with pytest.raises(ValueError):
        OpenUnmixSeparator("umx-unknown")


@pytest.fixture(scope="session")
def umx_separator():
    from stemsep.separation import get_separator

    return get_separator("umxhq", device="cpu")


@pytest.mark.slow
def test_get_separator_picks_openunmix_by_name(umx_separator):
    from stemsep.separation.openunmix import OpenUnmixSeparator

    assert isinstance(umx_separator, OpenUnmixSeparator)
    assert umx_separator.name == "umxhq"


@pytest.mark.slow
def test_openunmix_returns_four_stereo_stems(umx_separator, short_wav):
    result = umx_separator.separate(short_wav)
    assert set(result.stems) == {"drums", "bass", "other", "vocals"}
    for audio in result.stems.values():
        assert audio.shape == (2, SR * 3)
        assert np.isfinite(audio).all()


@pytest.mark.slow
def test_openunmix_handles_mono_array_and_resampling(umx_separator):
    mono_22k = np.zeros(22050 * 2, dtype="float32")  # cisza, mono, inne próbkowanie
    result = umx_separator.separate_waveform(mono_22k, 22050)
    assert result.sample_rate == 44100
    for audio in result.stems.values():
        assert audio.shape[0] == 2
        assert np.isfinite(audio).all()  # cisza nie może dać NaN
