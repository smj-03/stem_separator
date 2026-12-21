"""Testy modułu treningowego (stemsep.training) oraz adaptera CustomVocalSeparator."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from typer.testing import CliRunner

from stemsep import cli
from stemsep.evaluation import prepare_estimates, resolve_mode
from stemsep.separation import get_separator
from stemsep.separation.custom import CustomVocalSeparator
from stemsep.training import (
    TrainConfig,
    VocalSeparationDataset,
    VocalUNet,
    build_model,
    discover_tracks,
    load_checkpoint,
    save_checkpoint,
    train,
)

SR = 44100


def _write_fake_musdb(root: Path, duration_s: float = 1.5) -> Path:
    """Tworzy minimalny katalog MUSDB18-HQ z 1 utworem train i 1 oficjalnym utworem valid."""
    rng = np.random.default_rng(7)
    n_samples = round(duration_s * SR)
    # "Actions - One Minute Smile" należy do oficjalnego podziału walidacyjnego MUSDB18
    for track_name in ("Synthetic - Train Song", "Actions - One Minute Smile"):
        tdir = root / "train" / track_name
        tdir.mkdir(parents=True)
        stems = {
            name: rng.uniform(-0.15, 0.15, size=(n_samples, 2)).astype("float32")
            for name in ("drums", "bass", "other", "vocals")
        }
        for name, audio in stems.items():
            sf.write(tdir / f"{name}.wav", audio, SR, subtype="FLOAT")
        sf.write(tdir / "mixture.wav", sum(stems.values()), SR, subtype="FLOAT")
    return root


def test_vocal_unet_mixture_consistency_loss_and_checkpoint_roundtrip(tmp_path):
    model = build_model("unet", base_channels=8, depth=3, n_fft=512, hop_length=128)
    assert isinstance(model, VocalUNet)

    # Nieparzysta długość sprawdza poprawne dopełnianie i przycinanie osi czasu STFT
    mix = torch.randn(2, 2, 12345)
    target = torch.stack([mix * 0.4, mix * 0.6], dim=1)

    loss = model.compute_loss(mix, target)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())

    model.eval()
    with torch.no_grad():
        est = model.separate(mix)
    assert est.shape == (2, 2, 2, 12345)
    # Suma masek softmax == 1 -> vocals + accompaniment odtwarza miks
    torch.testing.assert_close(est[:, 0] + est[:, 1], mix, atol=1e-4, rtol=1e-4)

    ckpt_path = save_checkpoint(tmp_path / "model.pt", model, epoch=3, best_val_loss=0.123)
    restored, meta = load_checkpoint(ckpt_path, device="cpu")
    assert meta["epoch"] == 3
    assert meta["best_val_loss"] == pytest.approx(0.123)
    restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(restored.separate(mix), est)


def test_dataset_train_augmentation_and_val_determinism(tmp_path):
    musdb_root = _write_fake_musdb(tmp_path / "musdb", duration_s=1.2)
    train_tracks = discover_tracks(musdb_root, subset="train", split="train")
    val_tracks = discover_tracks(musdb_root, subset="train", split="valid")
    assert len(train_tracks) == 1
    assert len(val_tracks) == 1

    train_ds = VocalSeparationDataset(
        train_tracks, chunk_s=0.5, augment=True, samples_per_epoch=4, remix_prob=0.5
    )
    mix, target = train_ds[0]
    assert mix.shape == (2, round(0.5 * SR))
    assert target.shape == (2, 2, round(0.5 * SR))
    assert float(mix.abs().max()) <= 1.0 + 1e-6
    torch.testing.assert_close(target[0] + target[1], mix, atol=1e-5, rtol=1e-5)

    val_ds = VocalSeparationDataset(val_tracks, chunk_s=0.5, augment=False, chunks_per_track=2)
    assert len(val_ds) == 2
    m1, t1 = val_ds[0]
    m2, t2 = val_ds[0]
    torch.testing.assert_close(m1, m2)
    torch.testing.assert_close(t1, t2)


def test_train_resume_custom_separator_and_eval_integration(tmp_path):
    musdb_root = _write_fake_musdb(tmp_path / "musdb", duration_s=1.0)
    out_dir = tmp_path / "run"

    cfg = TrainConfig(
        data_root=musdb_root,
        out_dir=out_dir,
        base_channels=8,
        depth=3,
        chunk_s=0.5,
        batch_size=2,
        epochs=1,
        steps_per_epoch=2,
        val_chunks_per_track=1,
        num_workers=0,
        device="cpu",
        amp=False,
    )
    history1, best_path = train(cfg)
    assert len(history1) == 1
    assert best_path.is_file()
    assert (out_dir / "last.pt").is_file()
    assert (out_dir / "history.csv").is_file()

    # Wznowienie do 2. epoki dopisuje kolejną linię historii
    cfg_resume = TrainConfig(
        data_root=musdb_root,
        out_dir=out_dir,
        base_channels=8,
        depth=3,
        chunk_s=0.5,
        batch_size=2,
        epochs=2,
        steps_per_epoch=2,
        val_chunks_per_track=1,
        num_workers=0,
        device="cpu",
        amp=False,
        resume=out_dir / "last.pt",
    )
    history2, _ = train(cfg_resume)
    assert len(history2) == 1
    assert history2[0]["epoch"] == 2.0

    # Ładowanie przez get_separator (zarówno ścieżka .pt, jak i prefiks custom:)
    sep = get_separator(str(best_path), device="cpu")
    assert isinstance(sep, CustomVocalSeparator)
    assert sep.name == "custom-run"
    assert sep.stem_names == ["vocals", "accompaniment"]
    assert resolve_mode(sep.stem_names, "auto") == "2stems"

    # Test składania okien (overlap-add) oraz resamplingu i wejścia mono
    sep.segment_s = 0.4
    sep.overlap_s = 0.1
    mono_22k = np.random.default_rng(0).uniform(-0.2, 0.2, size=(1, 22050)).astype("float32")
    res = sep.separate_waveform(mono_22k, sample_rate=22050)
    assert res.sample_rate == SR
    assert set(res.stems) == {"vocals", "accompaniment"}
    assert res.stems["vocals"].shape[0] == 2
    assert abs(res.stems["vocals"].shape[1] - SR) <= 4
    est_2stems = prepare_estimates(res.stems, "2stems")
    assert set(est_2stems) == {"vocals", "accompaniment"}

    # Prefiks custom: oraz obsługa nieistniejącego pliku
    sep_prefixed = get_separator(f"custom:{best_path}", device="cpu")
    assert isinstance(sep_prefixed, CustomVocalSeparator)
    with pytest.raises(FileNotFoundError):
        get_separator(str(tmp_path / "missing.pt"), device="cpu")


def test_cli_train_command(tmp_path):
    musdb_root = _write_fake_musdb(tmp_path / "musdb", duration_s=0.8)
    out_dir = tmp_path / "cli_run"
    runner = CliRunner()
    res = runner.invoke(
        cli.app,
        [
            "train",
            "--data-root",
            str(musdb_root),
            "--out",
            str(out_dir),
            "--base-channels",
            "8",
            "--depth",
            "3",
            "--chunk-s",
            "0.5",
            "--batch-size",
            "2",
            "--epochs",
            "1",
            "--steps-per-epoch",
            "1",
            "--num-workers",
            "0",
            "--device",
            "cpu",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "best.pt").is_file()
    assert "Best checkpoint saved" in res.output
