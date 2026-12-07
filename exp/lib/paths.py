"""Shared dataset, model, and output path constants for sref experiments."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PALETTE_ROOT = PROJECT_ROOT.parent / "Irodori-TTS-Palette"

BASE_MODEL_PATH = Path(
    "/home/plat/.cache/irodori-palette/hub/"
    "models--Aratako--Irodori-TTS-v4.1-Small/snapshots/"
    "2b28324dc263ed5e6638b3cf3dd94c82ead07b4b/model.safetensors"
)
CODEC_PATH = Path(
    "/home/plat/.cache/irodori-palette/hub/"
    "models--Aratako--Semantic-DACVAE-Japanese-32dim/snapshots/"
    "47376ee24834d7a05a48ebabfe3cde29b3c5e214/weights.pth"
)

DATASET_ROOT = PALETTE_ROOT / "data/speaker_inversion/dataset_v1"
TRAINING_MANIFEST_PATH = DATASET_ROOT / "training_manifest.jsonl"
CACHED_TRAINING_MANIFEST_PATH = Path(
    "/home/plat/.cache/irodori-palette/speaker_inversion_datasets/df8e65e64634624b/manifest.jsonl"
)
CHARACTERS_PATH = DATASET_ROOT / "characters.jsonl"
AUDIO_MANIFEST_PATH = DATASET_ROOT / "manifest.jsonl"

ECAPA_MODEL_DIR = Path(
    "/media/plat/WDC20/huggingface/hub/"
    "models--speechbrain--spkrec-ecapa-voxceleb/snapshots/"
    "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
)
UV_CACHE_DIR = PALETTE_ROOT / ".cache/uv"

OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
EXP_ROOT = PROJECT_ROOT / "exp"
