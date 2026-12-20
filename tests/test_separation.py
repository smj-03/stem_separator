import json
import os
import subprocess
import sys
import time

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

    # Mono -> stereo musi zachować dokładnie poziom 0 dB (bez -3 dB z ffmpeg -ac 2)
    mono_path = tmp_path / "mono_22k.wav"
    sf.write(mono_path, np.full((22050, 1), 0.25, dtype="float32"), 22050)
    decoded = load_audio(mono_path, SR, channels=2)
    assert decoded.shape[0] == 2
    assert abs(decoded.shape[1] - SR) <= 16
    # Pomijamy skrajne próbki filtru resamplingu i sprawdzamy poziom w środku sygnału
    mid = decoded[:, 1000:-1000]
    np.testing.assert_allclose(mid[0], 0.25, atol=1e-4)
    np.testing.assert_allclose(mid[1], 0.25, atol=1e-4)

    # Stereo -> mono: średnia kanałów bez +3 dB
    stereo_dc = tmp_path / "stereo_dc.wav"
    sf.write(stereo_dc, np.column_stack([np.full(4410, 0.2), np.full(4410, 0.6)]), SR)
    mono_out = load_audio(stereo_dc, SR, channels=1)
    assert mono_out.shape == (1, 4410)
    np.testing.assert_allclose(mono_out, 0.4, atol=1e-4)

    with pytest.raises(RuntimeError, match="ffprobe failed"):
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


def _launcher_with_child(tmp_path):
    """Polecenie, które (jak uv) uruchamia osobny proces Pythona i zapisuje jego PID do pliku."""
    pid_file = tmp_path / "child.pid"
    launcher = tmp_path / "launcher.py"
    launcher.write_text(
        "\n".join(
            [
                "import subprocess, sys, time",
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])",
                f"open({str(pid_file)!r}, 'w').write(str(p.pid))",
                "time.sleep(30)",
            ]
        )
    )
    return [sys.executable, str(launcher)], pid_file


def _assert_child_exits(pid_file):
    child_pid = int(pid_file.read_text())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    os.kill(child_pid, 9)
    pytest.fail(f"Child process {child_pid} was left running")


def test_spleeter_ctrl_c_kills_process_group(tmp_path, monkeypatch):
    from stemsep.separation.spleeter import _run_in_process_group

    cmd, pid_file = _launcher_with_child(tmp_path)
    real_communicate = subprocess.Popen.communicate

    def interrupted_once(proc, timeout=None):
        # Ctrl+C przychodzi, gdy dziecko już działa; sprzątanie woła już prawdziwe communicate()
        monkeypatch.setattr(subprocess.Popen, "communicate", real_communicate)
        deadline = time.monotonic() + 5.0
        while not (pid_file.exists() and pid_file.read_text()):
            assert time.monotonic() < deadline
            time.sleep(0.02)
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted_once)
    with pytest.raises(KeyboardInterrupt):
        _run_in_process_group(cmd, env=os.environ.copy(), timeout_s=10)
    _assert_child_exits(pid_file)


def test_spleeter_error_paths_and_output_renaming(tmp_path, monkeypatch):
    import stemsep.separation.spleeter as spleeter_mod
    from stemsep.separation.spleeter import (
        SpleeterSeparator,
        SpleeterSeparatorError,
        _run_in_process_group,
    )

    sep = SpleeterSeparator("2stems", timeout_s=1.0)
    # _read_output zamienia accompaniment -> other
    np.save(tmp_path / "vocals.npy", np.ones((2, 10), dtype=np.float32))
    np.save(tmp_path / "accompaniment.npy", np.zeros((2, 10), dtype=np.float32))
    (tmp_path / "meta.json").write_text(
        json.dumps({"sample_rate": 44100, "stems": ["vocals", "accompaniment"]})
    )
    res = sep._read_output(tmp_path)
    assert set(res.stems) == {"vocals", "other"}

    # Prawdziwy timeout zabija całą grupę procesów: nie zostawia osieroconego dziecka
    cmd, pid_file = _launcher_with_child(tmp_path)
    with pytest.raises(SpleeterSeparatorError, match="timed out"):
        _run_in_process_group(cmd, env=os.environ.copy(), timeout_s=0.4)
    _assert_child_exits(pid_file)

    # Niezerowy kod wyjścia dołącza końcówkę stderr
    monkeypatch.setattr(spleeter_mod, "_run_in_process_group", lambda *a, **kw: (1, "line1\nboom"))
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


# --- KUIELab MDX-Net (ONNX): szybkie testy bez pobierania wag ---


def test_mdx_variants_match_registry_and_have_valid_chunk_geometry():
    from stemsep.separation import MDX_MODELS
    from stemsep.separation.mdx import VARIANTS

    assert set(VARIANTS) == set(MDX_MODELS)
    for specs in VARIANTS.values():
        assert [s.stem for s in specs] == ["drums", "bass", "other", "vocals"]
        for spec in specs:
            assert spec.gen_size > 0
            assert spec.chunk_size == spec.hop_length * (spec.dim_t - 1)


def test_mdx_rejects_unknown_model():
    from stemsep.separation.mdx import MdxSeparator

    with pytest.raises(ValueError, match="Unknown MDX-Net model"):
        MdxSeparator("mdx-unknown")


def test_get_separator_routes_mdx_and_keeps_demucs_mdx_extra(monkeypatch):
    from stemsep.separation import get_separator
    import stemsep.separation.demucs as demucs_mod
    import stemsep.separation.mdx as mdx_mod

    seen: list[tuple[str, str, str | None]] = []

    class StubMdx:
        def __init__(self, model, device=None):
            seen.append(("mdx", model, device))

    class StubDemucs:
        def __init__(self, model, device=None, progress=False):
            seen.append(("demucs", model, device))

    monkeypatch.setattr(mdx_mod, "MdxSeparator", StubMdx)
    monkeypatch.setattr(demucs_mod, "DemucsSeparator", StubDemucs)

    get_separator("mdx-a", device="cpu")
    get_separator("mdx-b", device="cuda")
    # mdx_extra należy do rodziny Demucs (Hybrid Demucs v3), nie do KUIELab MDX-Net
    get_separator("mdx_extra", device="cpu")
    assert seen == [
        ("mdx", "mdx-a", "cpu"),
        ("mdx", "mdx-b", "cuda"),
        ("demucs", "mdx_extra", "cpu"),
    ]


def test_mdx_stft_istft_roundtrip_and_chunking():
    from stemsep.separation.mdx import _separate_stem, _StemSpec

    # Małe okno STFT przyspiesza test, a częstotliwość 440 Hz leży dużo poniżej obcięcia dim_f
    spec = _StemSpec(
        stem="drums",
        filename="fake.onnx",
        n_fft=512,
        dim_t=16,
        sha256="",
        dim_f=128,
        hop_length=128,
    )

    for length in (500, spec.gen_size, spec.gen_size * 2 + 333):
        t = np.arange(length, dtype=np.float32) / SR
        audio = np.stack([0.3 * np.sin(2 * np.pi * 440 * t), 0.2 * np.cos(2 * np.pi * 880 * t)])
        shapes: list[tuple[int, ...]] = []
        chunks_done = 0

        def identity(x: np.ndarray, seen: list[tuple[int, ...]] = shapes) -> np.ndarray:
            seen.append(x.shape)
            return x

        def tick() -> None:
            nonlocal chunks_done
            chunks_done += 1

        out = _separate_stem(audio, spec, identity, on_chunk=tick)
        assert out.shape == audio.shape
        assert chunks_done == len(shapes)
        assert all(shape == (1, 4, spec.dim_f, spec.dim_t) for shape in shapes)
        # Wnętrze sygnału (poza krótkim brzegiem zero-paddingu na początku i końcu) wraca bez strat
        np.testing.assert_allclose(out[:, 256:-256], audio[:, 256:-256], atol=1e-4)


def test_mdx_ensure_model_caches_verifies_checksum_and_handles_errors(tmp_path, monkeypatch):
    import hashlib
    import io
    import urllib.error
    import urllib.request

    from stemsep.separation.mdx import MdxSeparatorError, _ensure_model, _StemSpec

    payload = b"fake-onnx-model-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    spec = _StemSpec(
        stem="vocals", filename="fake_vocals.onnx", n_fft=512, dim_t=16, sha256=digest
    )

    downloads = 0

    def fake_urlopen(url, timeout=None):
        nonlocal downloads
        downloads += 1
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    path = _ensure_model(spec, tmp_path)
    assert path == tmp_path / "fake_vocals.onnx"
    assert path.read_bytes() == payload
    assert downloads == 1

    # Drugie wywołanie korzysta z cache bez ponownego pobierania
    assert _ensure_model(spec, tmp_path) == path
    assert downloads == 1

    # Uszkodzony plik w cache powoduje ponowne pobranie
    path.write_bytes(b"corrupted")
    assert _ensure_model(spec, tmp_path) == path
    assert path.read_bytes() == payload
    assert downloads == 2

    # Błędna suma kontrolna po pobraniu rzuca MdxSeparatorError i sprząta plik tymczasowy
    bad_spec = _StemSpec(
        stem="vocals", filename="bad_vocals.onnx", n_fft=512, dim_t=16, sha256="0" * 64
    )
    with pytest.raises(MdxSeparatorError, match="Checksum mismatch"):
        _ensure_model(bad_spec, tmp_path)
    assert not (tmp_path / "bad_vocals.onnx").exists()
    assert not list(tmp_path.glob("*.tmp"))

    # Błąd sieciowy rzuca MdxSeparatorError
    def fail_urlopen(url, timeout=None):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", fail_urlopen)
    with pytest.raises(MdxSeparatorError, match="Failed to download"):
        _ensure_model(bad_spec, tmp_path)


def test_mdx_progress_and_empty_audio(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from stemsep.separation import mdx as mdx_mod

    fake_specs = tuple(
        mdx_mod._StemSpec(
            stem=s,
            filename=f"{s}.onnx",
            n_fft=512,
            dim_t=16,
            sha256="",
            dim_f=128,
            hop_length=128,
        )
        for s in ("drums", "bass", "other", "vocals")
    )
    monkeypatch.setitem(mdx_mod.VARIANTS, "mdx-a", fake_specs)
    monkeypatch.setattr(mdx_mod, "_ensure_model", lambda spec, cache: tmp_path / spec.filename)

    class StubSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def run(self, _outputs, inputs):
            return [inputs["input"] * 0.25]

    sep = mdx_mod.MdxSeparator("mdx-a", device="cpu", cache_dir=tmp_path)
    monkeypatch.setattr(sep, "_open_session", lambda _path: StubSession())

    progress: list[float] = []
    res = sep._separate_array(np.zeros((2, 4000), dtype=np.float32), on_progress=progress.append)
    assert set(res.stems) == {"drums", "bass", "other", "vocals"}
    assert all(a.shape == (2, 4000) for a in res.stems.values())
    assert progress == sorted(progress)
    assert progress[-1] == 1.0

    # Puste audio nie dzieli przez zero i kończy się postępem 1.0
    empty_progress: list[float] = []
    empty_res = sep._separate_array(
        np.zeros((2, 0), dtype=np.float32), on_progress=empty_progress.append
    )
    assert all(a.shape == (2, 0) for a in empty_res.stems.values())
    assert empty_progress == [1.0]


# --- KUIELab MDX-Net: prawdziwe wagi ONNX (~120 MB na wariant, w ~/.cache/mdxnet) ---


@pytest.mark.slow
def test_mdx_a_returns_four_stereo_stems(short_wav):
    from stemsep.separation import get_separator
    from stemsep.separation.mdx import MdxSeparator

    sep = get_separator("mdx-a", device="cpu")
    assert isinstance(sep, MdxSeparator)
    assert sep.name == "mdx-a"
    assert sep.device == "cpu"

    progress: list[float] = []
    result = sep.separate(short_wav, on_progress=progress.append)
    assert result.sample_rate == 44100
    assert set(result.stems) == {"drums", "bass", "other", "vocals"}
    for audio in result.stems.values():
        assert audio.shape == (2, SR * 3)
        assert np.isfinite(audio).all()
    assert progress == sorted(progress)
    assert progress[-1] == 1.0


@pytest.mark.slow
def test_mdx_b_handles_mono_array_and_resampling():
    from stemsep.separation import get_separator
    from stemsep.separation.mdx import MdxSeparator

    sep = get_separator("mdx-b", device="cpu")
    assert isinstance(sep, MdxSeparator)
    assert sep.name == "mdx-b"

    mono_22k = np.zeros(22050 * 2, dtype="float32")  # cisza, mono, inne próbkowanie
    result = sep.separate_waveform(mono_22k, 22050)
    assert result.sample_rate == 44100
    assert set(result.stems) == {"drums", "bass", "other", "vocals"}
    for audio in result.stems.values():
        assert audio.shape[0] == 2
        assert np.isfinite(audio).all()  # cisza nie może dać NaN
