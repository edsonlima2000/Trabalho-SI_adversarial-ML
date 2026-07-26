from dataclasses import dataclass
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
IMAGES_DIR = RESULTS_DIR / "images"
CHARTS_DIR = RESULTS_DIR / "charts"
LOGS_DIR = RESULTS_DIR / "logs"

STANDARD_MODEL_PATH = MODELS_DIR / "cnn_standard.pth"
ADVERSARIAL_MODEL_PATH = MODELS_DIR / "cnn_adversarial.pth"
EVALUATION_PATH = METRICS_DIR / "evaluation.csv"
PER_SAMPLE_PATH = METRICS_DIR / "per_sample.csv"

CLASS_NAMES = [
    "Camiseta", "Calça", "Pulôver", "Vestido", "Casaco",
    "Sandália", "Camisa", "Tênis", "Bolsa", "Bota",
]


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    epochs: int = 10
    batch_size: int = 128
    learning_rate: float = 0.001
    epsilon: float = 0.15
    device: str = "cpu"
    num_workers: int = 0


SETTINGS = Settings()


def ensure_directories() -> None:
    for path in (
        DATA_DIR, MODELS_DIR, METRICS_DIR, IMAGES_DIR, CHARTS_DIR, LOGS_DIR
    ):
        path.mkdir(parents=True, exist_ok=True)


def set_reproducibility(seed: int = SETTINGS.seed) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
