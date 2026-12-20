"""Wybór urządzenia obliczeniowego wspólny dla backendów opartych na PyTorchu."""

import torch


def default_device() -> str:
    """Wybiera domyślne urządzenie: CUDA, jeśli jest dostępna, w przeciwnym razie CPU."""
    # MPS trzeba włączyć jawnie (device="mps"): modele separacji korzystają z operacji STFT
    # i liczb zespolonych, które MPS obsługuje słabo, więc na Macu domyślnie jest CPU.
    return "cuda" if torch.cuda.is_available() else "cpu"
