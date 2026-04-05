"""Local path and environment settings for the Pythia sharpness notebook."""

from __future__ import annotations

import os
from pathlib import Path


ENV_FILE = Path(__file__).resolve().parent / ".env"


def _load_dotenv(env_path: Path) -> dict[str, str]:
    if not env_path.exists():
        raise FileNotFoundError(f"Missing env file: {env_path}")

    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"Invalid env line: {raw_line}")
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


_ENV = _load_dotenv(ENV_FILE)

HF_HOME = Path(_ENV["HF_HOME"])
HF_HUB_CACHE = HF_HOME / "hub"
HF_DATASETS_CACHE = HF_HOME / "datasets"

MODEL_70M_PATH = Path(_ENV["MODEL_70M_PATH"])
MODEL_410M_PATH = Path(_ENV["MODEL_410M_PATH"])
TOKENIZED_TRAIN_ARROW = Path(_ENV["TOKENIZED_TRAIN_ARROW"])
TOKENIZED_VALID_ARROW = Path(_ENV["TOKENIZED_VALID_ARROW"])

HF_HUB_DISABLE_SYMLINKS_WARNING = _ENV.get("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
HF_HUB_OFFLINE = _ENV.get("HF_HUB_OFFLINE", "1")
TRANSFORMERS_OFFLINE = _ENV.get("TRANSFORMERS_OFFLINE", "1")


def configure_hf_environment() -> None:
    os.environ["HF_HOME"] = str(HF_HOME)
    os.environ["HF_HUB_CACHE"] = str(HF_HUB_CACHE)
    os.environ["HF_DATASETS_CACHE"] = str(HF_DATASETS_CACHE)
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = HF_HUB_DISABLE_SYMLINKS_WARNING
    os.environ["HF_HUB_OFFLINE"] = HF_HUB_OFFLINE
    os.environ["TRANSFORMERS_OFFLINE"] = TRANSFORMERS_OFFLINE


def validate_paths() -> None:
    required_paths = [
        HF_HOME,
        MODEL_70M_PATH,
        MODEL_410M_PATH,
        TOKENIZED_TRAIN_ARROW,
        TOKENIZED_VALID_ARROW,
    ]
    for path in required_paths:
        assert path.exists(), path
