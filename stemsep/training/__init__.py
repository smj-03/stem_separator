"""Trening własnego modelu 2-stemowego (vocals / accompaniment) na MUSDB18-HQ."""

from stemsep.training.dataset import TrackEntry, VocalSeparationDataset, discover_tracks
from stemsep.training.model import (
    ARCHITECTURES,
    STEMS,
    BaseVocalModel,
    VocalUNet,
    build_model,
    load_checkpoint,
    save_checkpoint,
)
from stemsep.training.train import TrainConfig, train, training_device

__all__ = [
    "ARCHITECTURES",
    "STEMS",
    "BaseVocalModel",
    "TrackEntry",
    "TrainConfig",
    "VocalSeparationDataset",
    "VocalUNet",
    "build_model",
    "discover_tracks",
    "load_checkpoint",
    "save_checkpoint",
    "train",
    "training_device",
]
