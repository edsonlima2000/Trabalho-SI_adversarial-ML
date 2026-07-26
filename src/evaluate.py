import argparse
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import (
    ADVERSARIAL_MODEL_PATH, CHARTS_DIR, EVALUATION_PATH, IMAGES_DIR, LOGS_DIR,
    PER_SAMPLE_PATH, SETTINGS, STANDARD_MODEL_PATH, ensure_directories,
    set_reproducibility,
)
from .dataset import get_data_loader
from .fgsm import generate_adversarial
from .metrics import calculate_metrics
from .model import FashionCNN
from .training import configure_logger
from .visualization import save_comparison_chart, save_examples


def load_model(path: Path) -> tuple[FashionCNN, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {path}. Execute o treinamento.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = FashionCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def evaluate_model(model: nn.Module, loader, epsilon: float) -> tuple[dict, pd.DataFrame, tuple]:
    labels_all, clean_all, adv_all = [], [], []
    clean_conf_all, adv_conf_all = [], []
    example_batch = None
    started = time.perf_counter()
    for images, labels in loader:
        adversarial = generate_adversarial(model, images, labels, epsilon)
        with torch.no_grad():
            clean_probabilities = model(images).softmax(1)
            adv_probabilities = model(adversarial).softmax(1)
        clean_conf, clean_pred = clean_probabilities.max(1)
        adv_conf, adv_pred = adv_probabilities.max(1)
        if example_batch is None:
            example_batch = (images, adversarial, labels, clean_pred, adv_pred)
        labels_all.append(labels.numpy())
        clean_all.append(clean_pred.numpy())
        adv_all.append(adv_pred.numpy())
        clean_conf_all.append(clean_conf.numpy())
        adv_conf_all.append(adv_conf.numpy())
    elapsed = time.perf_counter() - started
    arrays = [np.concatenate(items) for items in (
        labels_all, clean_all, adv_all, clean_conf_all, adv_conf_all
    )]
    metrics = calculate_metrics(*arrays, inference_seconds=elapsed)
    samples = pd.DataFrame({
        "label": arrays[0],
        "clean_prediction": arrays[1],
        "adversarial_prediction": arrays[2],
        "clean_confidence": arrays[3],
        "adversarial_confidence": arrays[4],
        "originally_correct": arrays[1] == arrays[0],
        "attack_success": (arrays[1] == arrays[0]) & (arrays[2] != arrays[0]),
    })
    return asdict(metrics), samples, example_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia os dois modelos com FGSM.")
    parser.add_argument("--limit-test", type=int)
    args = parser.parse_args()
    ensure_directories()
    set_reproducibility()
    logger = configure_logger("evaluate", LOGS_DIR / "evaluation.log")
    loader = get_data_loader(train=False, limit=args.limit_test)
    rows, sample_frames = [], []
    standard_examples = None

    for name, path in (
        ("standard", STANDARD_MODEL_PATH),
        ("adversarial", ADVERSARIAL_MODEL_PATH),
    ):
        model, checkpoint = load_model(path)
        metric, samples, examples = evaluate_model(model, loader, SETTINGS.epsilon)
        metric.update({
            "model": name,
            "training_seconds": checkpoint.get("training_seconds", np.nan),
            "epsilon": SETTINGS.epsilon,
        })
        rows.append(metric)
        samples.insert(0, "model", name)
        sample_frames.append(samples)
        logger.info("%s: %s", name, metric)
        if name == "standard":
            standard_examples = examples

    metrics_df = pd.DataFrame(rows)
    standard_adv = metrics_df.loc[
        metrics_df.model == "standard", "adversarial_accuracy"
    ].iloc[0]
    protected_adv = metrics_df.loc[
        metrics_df.model == "adversarial", "adversarial_accuracy"
    ].iloc[0]
    metrics_df["robustness_gain"] = protected_adv - standard_adv
    metrics_df.to_csv(EVALUATION_PATH, index=False)
    pd.concat(sample_frames, ignore_index=True).to_csv(PER_SAMPLE_PATH, index=False)
    save_comparison_chart(metrics_df, CHARTS_DIR / "model_comparison.png")
    save_examples(*standard_examples, IMAGES_DIR / "adversarial_examples.png")
    logger.info("Evidências exportadas para %s", EVALUATION_PATH.parent)


if __name__ == "__main__":
    main()
