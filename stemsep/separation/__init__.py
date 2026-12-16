from stemsep.separation.base import BaseSeparator, ProgressCallback, SeparationResult

__all__ = ["BaseSeparator", "ProgressCallback", "SeparationResult", "get_separator"]

OPENUNMIX_MODELS = ("umxhq", "umx", "umxl")


def get_separator(model: str, device: str | None = None) -> BaseSeparator:
    """Tworzy separator na podstawie nazwy modelu.

    - umxhq, umx, umxl uruchamiają Open-Unmix,
    - każda inna nazwa jest traktowana jako model Demucs (np. htdemucs, htdemucs_ft).

    Importy są leniwe, żeby ładować tylko bibliotekę wybranego modelu.
    """
    if model in OPENUNMIX_MODELS:
        from stemsep.separation.openunmix import OpenUnmixSeparator

        return OpenUnmixSeparator(model, device=device)

    from stemsep.separation.demucs import DemucsSeparator

    return DemucsSeparator(model, device=device, progress=True)
