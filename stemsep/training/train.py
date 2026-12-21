"""Pętla treningowa z wznawianiem, logowaniem CSV i walidacją SI-SDR."""

from collections.abc import Callable
import csv
from dataclasses import dataclass
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from stemsep.evaluation.metrics import compute_si_sdr
from stemsep.training.dataset import VocalSeparationDataset, discover_tracks
from stemsep.training.model import BaseVocalModel, build_model, load_checkpoint, save_checkpoint

HISTORY_COLUMNS = [
    "epoch",
    "train_loss",
    "val_loss",
    "val_vocals_si_sdr",
    "val_acc_si_sdr",
    "lr",
    "epoch_s",
]

EpochCallback = Callable[[dict[str, float]], None]


def training_device(requested: str | None = None) -> str:
    """Wybiera urządzenie do treningu: CUDA -> MPS -> CPU.

    W przeciwieństwie do domyślnej inferencji (device.py), własny model wykonuje STFT na CPU
    gdy działa na MPS, więc trening może bezpiecznie korzystać z GPU Apple Silicon.
    """
    if requested is not None:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class TrainConfig:
    """Konfiguracja pojedynczego przebiegu treningowego na MUSDB18-HQ."""

    data_root: Path = Path("data/external/musdb18hq")
    out_dir: Path = Path("checkpoints/vocal_unet")
    arch: str = "unet"
    base_channels: int = 32
    depth: int = 5
    chunk_s: float = 4.0
    batch_size: int = 8
    epochs: int = 50
    steps_per_epoch: int = 200
    val_chunks_per_track: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-4
    remix_prob: float = 0.5
    num_workers: int = 2
    device: str | None = None
    seed: int = 42
    amp: bool = True
    resume: Path | None = None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    """Nadaje każdemu workerowi DataLoadera unikalny seed dla losowych augmentacji."""
    base_seed = torch.initial_seed() % (2**32)
    random.seed(base_seed + worker_id)
    np.random.seed(base_seed + worker_id)


@torch.no_grad()
def evaluate_loader(
    model: BaseVocalModel,
    loader: DataLoader,
    device: str,
) -> dict[str, float]:
    """Liczy średnią stratę walidacyjną oraz medianę SI-SDR (vocals i accompaniment)."""
    model.eval()
    losses: list[float] = []
    voc_sdrs: list[float] = []
    acc_sdrs: list[float] = []

    for mix, target in loader:
        mix_dev = mix.to(device, non_blocking=True)
        target_dev = target.to(device, non_blocking=True)
        loss = model.compute_loss(mix_dev, target_dev)
        losses.append(float(loss.item()))

        est = model.separate(mix_dev).cpu().numpy()
        ref = target.numpy()
        for i in range(ref.shape[0]):
            voc_sdrs.append(compute_si_sdr(ref[i, 0], est[i, 0], model.sample_rate))
            acc_sdrs.append(compute_si_sdr(ref[i, 1], est[i, 1], model.sample_rate))

    def _nanmedian(vals: list[float]) -> float:
        arr = np.asarray(vals, dtype=np.float64)
        valid = arr[~np.isnan(arr)]
        return float(np.median(valid)) if valid.size else float("nan")

    return {
        "val_loss": float(np.mean(losses)) if losses else float("nan"),
        "val_vocals_si_sdr": _nanmedian(voc_sdrs),
        "val_acc_si_sdr": _nanmedian(acc_sdrs),
    }


def _append_history(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row[k] for k in HISTORY_COLUMNS})


def train(
    config: TrainConfig,
    *,
    on_epoch: EpochCallback | None = None,
) -> tuple[list[dict[str, float]], Path]:
    """Trenuje model 2-stemowy i zapisuje `last.pt`, `best.pt` oraz `history.csv`."""
    _seed_everything(config.seed)
    device = training_device(config.device)
    use_amp = config.amp and device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if device == "cuda":
        # Przyspieszenie konwolucji 2D i TF32 na GPU Ampere/Hopper (L4, A100, H100)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_tracks = discover_tracks(config.data_root, subset="train", split="train")
    val_tracks = discover_tracks(config.data_root, subset="train", split="valid")

    train_ds = VocalSeparationDataset(
        train_tracks,
        chunk_s=config.chunk_s,
        augment=True,
        samples_per_epoch=config.steps_per_epoch * config.batch_size,
        remix_prob=config.remix_prob,
    )
    val_ds = VocalSeparationDataset(
        val_tracks,
        chunk_s=config.chunk_s,
        augment=False,
        chunks_per_track=config.val_chunks_per_track,
    )

    pin = device == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin,
        worker_init_fn=_worker_init_fn if config.num_workers > 0 else None,
        persistent_workers=config.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin,
    )

    start_epoch = 1
    best_val_loss = float("inf")
    if config.resume is not None:
        model, ckpt = load_checkpoint(config.resume, device=device)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    else:
        ckpt = None
        model = build_model(
            config.arch,
            base_channels=config.base_channels,
            depth=config.depth,
        ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.epochs), eta_min=config.lr * 0.05
    )
    if ckpt is not None:
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])

    # GradScaler jest potrzebny tylko dla float16; bfloat16 (L4/A100/H100) ma pełny zakres wykładnika
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    config.out_dir.mkdir(parents=True, exist_ok=True)
    best_path = config.out_dir / "best.pt"
    last_path = config.out_dir / "last.pt"
    history_path = config.out_dir / "history.csv"
    history: list[dict[str, float]] = []

    for epoch in range(start_epoch, config.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_losses: list[float] = []

        for mix, target in train_loader:
            mix = mix.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss = model.compute_loss(mix, target)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        val_metrics = evaluate_loader(model, val_loader, device)
        row: dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_metrics["val_loss"],
            "val_vocals_si_sdr": val_metrics["val_vocals_si_sdr"],
            "val_acc_si_sdr": val_metrics["val_acc_si_sdr"],
            "lr": float(current_lr),
            "epoch_s": time.perf_counter() - t0,
        }
        history.append(row)
        _append_history(history_path, row)

        if row["val_loss"] < best_val_loss:
            best_val_loss = row["val_loss"]
            save_checkpoint(
                best_path,
                model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_loss=best_val_loss,
            )
        save_checkpoint(
            last_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_loss=best_val_loss,
        )

        if on_epoch is not None:
            on_epoch(row)

    return history, best_path if best_path.exists() else last_path
