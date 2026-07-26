from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EvaluationMetrics:
    clean_accuracy: float
    adversarial_accuracy: float
    attack_success_rate: float
    mean_clean_confidence: float
    mean_adversarial_confidence: float
    accuracy_drop: float
    inference_seconds: float
    evaluated_samples: int


def attack_success_rate(
    labels: np.ndarray,
    clean_predictions: np.ndarray,
    adversarial_predictions: np.ndarray,
) -> float:
    originally_correct = clean_predictions == labels
    denominator = int(originally_correct.sum())
    if denominator == 0:
        return 0.0
    successful = originally_correct & (adversarial_predictions != labels)
    return float(successful.sum() / denominator)


def calculate_metrics(
    labels: np.ndarray,
    clean_predictions: np.ndarray,
    adversarial_predictions: np.ndarray,
    clean_confidences: np.ndarray,
    adversarial_confidences: np.ndarray,
    inference_seconds: float,
) -> EvaluationMetrics:
    clean_accuracy = float(np.mean(clean_predictions == labels))
    adversarial_accuracy = float(np.mean(adversarial_predictions == labels))
    return EvaluationMetrics(
        clean_accuracy=clean_accuracy,
        adversarial_accuracy=adversarial_accuracy,
        attack_success_rate=attack_success_rate(
            labels, clean_predictions, adversarial_predictions
        ),
        mean_clean_confidence=float(np.mean(clean_confidences)),
        mean_adversarial_confidence=float(np.mean(adversarial_confidences)),
        accuracy_drop=clean_accuracy - adversarial_accuracy,
        inference_seconds=inference_seconds,
        evaluated_samples=len(labels),
    )
