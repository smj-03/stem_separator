from stemsep.separation.base import BaseSeparator, ProgressCallback, SeparationResult

__all__ = ["BaseSeparator", "ProgressCallback", "SeparationResult", "get_separator"]

# Nazwy modeli bez importu PyTorcha/ONNX Runtime, żeby importy backendów pozostały leniwe
OPENUNMIX_MODELS = ("umxhq", "umx", "umxl")
MDX_MODELS = ("mdx-a", "mdx-b")


def get_separator(
    model: str, device: str | None = None, *, progress: bool = False
) -> BaseSeparator:
    """Tworzy separator na podstawie nazwy modelu.

    - "spleeter-<wariant>" (np. spleeter-4stems) uruchamia Spleetera,
    - umxhq, umx, umxl uruchamiają Open-Unmix,
    - mdx-a, mdx-b uruchamiają KUIELab MDX-Net (ONNX),
    - każda inna nazwa jest traktowana jako model Demucs (np. htdemucs, htdemucs_ft, mdx_extra).

    Importy są leniwe, żeby ładować tylko bibliotekę wybranego modelu.
    """
    if model.startswith("spleeter"):
        from stemsep.separation.spleeter import SpleeterSeparator

        variant = model.removeprefix("spleeter").lstrip("-:") or "4stems"
        # Spleeter działa wyłącznie na CPU w osobnym procesie, parametr device pomijamy
        return SpleeterSeparator(variant)

    if model in OPENUNMIX_MODELS:
        from stemsep.separation.openunmix import OpenUnmixSeparator

        return OpenUnmixSeparator(model, device=device)

    if model in MDX_MODELS:
        from stemsep.separation.mdx import MdxSeparator

        return MdxSeparator(model, device=device)

    from stemsep.separation.demucs import DemucsSeparator

    return DemucsSeparator(model, device=device, progress=progress)
