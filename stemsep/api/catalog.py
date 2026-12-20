"""Modele dostępne w aplikacji webowej.

CLI przyjmuje dowolną nazwę modelu Demucsa, ale API ma jawną listę: nazwa trafia do
get_model(), który pobiera wagi z internetu, więc nie przepuszczamy tam dowolnego tekstu.
"""

from pydantic import BaseModel

FOUR_STEMS = ["drums", "bass", "other", "vocals"]


class ModelInfo(BaseModel):
    """Opis modelu wyświetlany w formularzu frontendu."""

    id: str
    family: str
    label: str
    description: str
    stems: list[str]


MODELS = [
    ModelInfo(
        id="htdemucs",
        family="Demucs",
        label="HT Demucs",
        description="Hybrid Transformer Demucs v4. Good quality, reasonably fast. Default.",
        stems=FOUR_STEMS,
    ),
    ModelInfo(
        id="htdemucs_ft",
        family="Demucs",
        label="HT Demucs fine-tuned",
        description="Bag of 4 fine-tuned HT Demucs models. Best quality, about 4x slower.",
        stems=FOUR_STEMS,
    ),
    ModelInfo(
        id="htdemucs_6s",
        family="Demucs",
        label="HT Demucs 6 stems",
        description="Adds guitar and piano stems (piano quality is limited).",
        stems=["drums", "bass", "other", "vocals", "guitar", "piano"],
    ),
    ModelInfo(
        id="mdx_extra",
        family="Demucs",
        label="MDX Extra",
        description="Hybrid Demucs v3 trained with extra data (MDX Challenge 2021).",
        stems=FOUR_STEMS,
    ),
    ModelInfo(
        id="umxhq",
        family="Open-Unmix",
        label="Open-Unmix HQ",
        description="Spectrogram BiLSTM baseline trained on MUSDB18-HQ.",
        stems=FOUR_STEMS,
    ),
    ModelInfo(
        id="umxl",
        family="Open-Unmix",
        label="Open-Unmix L",
        description="Larger Open-Unmix trained on ~400 h of extra data (CC BY-NC-SA 4.0).",
        stems=FOUR_STEMS,
    ),
]

MODEL_IDS = {model.id for model in MODELS}
DEFAULT_MODEL = "htdemucs"
