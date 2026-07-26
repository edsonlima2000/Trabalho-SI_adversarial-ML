import logging
import time
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.optim import Adam

from .config import SETTINGS, ensure_directories, set_reproducibility
from .dataset import get_data_loader
from .fgsm import generate_adversarial
from .model import FashionCNN


def configure_logger(name: str, log_path: Path) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def save_checkpoint(
    model: nn.Module,
    output_path: Path,
    training_type: str,
    elapsed_seconds: float,
    epochs: int,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "training_type": training_type,
            "training_seconds": elapsed_seconds,
            "epochs": epochs,
            "seed": SETTINGS.seed,
            "epsilon": SETTINGS.epsilon if training_type == "adversarial" else None,
        },
        output_path,
    )


def train(
    adversarial: bool,
    output_path: Path,
    epochs: int = SETTINGS.epochs,
    limit_train: Optional[int] = None,
) -> None:
    ensure_directories()
    set_reproducibility()
    training_type = "adversarial" if adversarial else "standard"
    logger = configure_logger(
        f"train_{training_type}",
        output_path.parents[1] / "results" / "logs" / f"train_{training_type}.log",
    )
    loader = get_data_loader(train=True, limit=limit_train)
    model = FashionCNN().to(SETTINGS.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=SETTINGS.learning_rate)
    started = time.perf_counter()

    logger.info(
        "Início: tipo=%s épocas=%d amostras=%d batch=%d dispositivo=%s",
        training_type, epochs, len(loader.dataset), SETTINGS.batch_size, SETTINGS.device,
    )
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = total = 0
        for images, labels in loader:
            images, labels = images.to(SETTINGS.device), labels.to(SETTINGS.device)
            optimizer.zero_grad(set_to_none=True)

            if adversarial:
                split = images.size(0) // 2
                clean_images, clean_labels = images[:split], labels[:split]
                source_images, source_labels = images[split:], labels[split:]
                adv_images = generate_adversarial(
                    model, source_images, source_labels, SETTINGS.epsilon, criterion
                )
                training_images = torch.cat((clean_images, adv_images), dim=0)
                training_labels = torch.cat((clean_labels, source_labels), dim=0)
                model.train()
            else:
                training_images, training_labels = images, labels

            logits = model(training_images)
            loss = criterion(logits, training_labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * training_labels.size(0)
            correct += (logits.argmax(1) == training_labels).sum().item()
            total += training_labels.size(0)

        logger.info(
            "Época %d/%d | loss=%.4f | acurácia_treino=%.4f",
            epoch, epochs, running_loss / total, correct / total,
        )

    elapsed = time.perf_counter() - started
    save_checkpoint(model, output_path, training_type, elapsed, epochs)
    logger.info("Modelo salvo em %s | tempo=%.2fs", output_path, elapsed)
